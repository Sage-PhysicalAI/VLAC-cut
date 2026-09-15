"""Raw-video and synchronized Oopsie recording for ARX rollouts.

This is a leaf module: it does not import the robot service or hardware
controller. The service supplies normalized samples through a callback.
"""

from __future__ import annotations

from collections import deque
import json
import logging
import os
import queue
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from episode_artifacts import operator_label_output_dir


LOGGER = logging.getLogger("vlac_arx_singlearm_service")

def ensure_rgb_uint8_image(image: Any, *, source_name: str, input_bgr: bool = False) -> np.ndarray:
    arr = np.asarray(image)
    if arr.ndim == 4 and arr.shape[0] == 1:
        arr = arr[0]
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError(f"{source_name} must be an HxWx3 image, got shape {arr.shape}")
    if arr.dtype != np.uint8:
        arr = np.clip(arr, 0, 255).astype(np.uint8)
    if input_bgr:
        arr = arr[..., ::-1].copy()
    return arr

@dataclass(frozen=True)
class RawVideoConfig:
    enabled: bool = False
    fps: float = 30.0
    output_dir: str = "logs/raw_rollout_videos"
    camera: str = "main_image"

    def __post_init__(self) -> None:
        if not np.isfinite(self.fps) or self.fps <= 0.0:
            raise ValueError(f"raw_video_fps must be finite and > 0, got {self.fps}")
        if not self.output_dir or not self.output_dir.strip():
            raise ValueError("raw_video_output_dir must not be empty")
        if self.camera not in ("main_image", "wrist_image"):
            raise ValueError(
                "raw_video_camera must be 'main_image' or 'wrist_image', "
                f"got {self.camera!r}"
            )


@dataclass(frozen=True)
class OopsieRecordingConfig:
    enabled: bool = False
    output_dir: str = "logs/oopsie_rollouts"
    lab_id: str = ""
    operator_name: str = ""
    policy_name: str = "openpi_pi05_dsrl"
    robot_name: str = "ARX X5"
    gripper_name: str = "ARX X5 gripper"
    queue_size: int = 180

    def __post_init__(self) -> None:
        if not self.output_dir or not self.output_dir.strip():
            raise ValueError("oopsie_output_dir must not be empty")
        if int(self.queue_size) < 1:
            raise ValueError("oopsie_queue_size must be >= 1")
        if self.enabled:
            if not self.lab_id.strip() or self.lab_id.strip() == "your_lab_id":
                raise ValueError(
                    "oopsie_lab_id is required and must be the registered Oopsie lab id"
                )
            if not self.operator_name.strip():
                raise ValueError("oopsie_operator_name is required")
            if (
                "/" in self.operator_name
                or "\x00" in self.operator_name
                or self.operator_name.strip() in (".", "..")
            ):
                raise ValueError(
                    "oopsie_operator_name must be one HDF5 group name without '/'"
                )
            if not self.policy_name.strip():
                raise ValueError("oopsie_policy_name is required")


class EpisodeRawVideoRecorder:
    """Write a continuous local MP4 on the rollout's synchronized timeline.

    The recorder never reads a camera. It only consumes the normalized RGB
    snapshots supplied by :class:`SynchronizedEpisodeRecorder`, so enabling it
    cannot compete with the robot controller for VideoCapture frames.
    """

    _CODEC = "h264/libx264-yuv420p"
    _METADATA_CHECKPOINT_INTERVAL_SEC = 5.0

    def __init__(
        self,
        config: RawVideoConfig,
        robot_id: str,
        *,
        cv2_module: Any | None = None,
        writer_factory: Any | None = None,
    ):
        self.config = config
        self.robot_id = robot_id
        self._cv2_module = cv2_module
        self._writer_factory = writer_factory
        self._lock = threading.RLock()
        self._writer: Any | None = None
        self._active = False
        self.episode_id: int | None = None
        self.instruction: str | None = None
        self.episode_dir: Path | None = None
        self.video_path: Path | None = None
        self.metadata_path: Path | None = None
        self._control_freq: int | None = None
        self._frame_size: tuple[int, int] | None = None
        self._start_monotonic: float | None = None
        self._started_at_unix_sec: float | None = None
        self._ended_at_unix_sec: float | None = None
        self._finalize_reason: str | None = None
        self._error: str | None = None
        self._finalization_complete = True
        self._frames: list[dict[str, Any]] = []
        self._last_metadata_checkpoint_monotonic: float | None = None

    @property
    def enabled(self) -> bool:
        return bool(self.config.enabled)

    @property
    def active(self) -> bool:
        with self._lock:
            return self._active

    def configure(self, config: RawVideoConfig) -> None:
        with self._lock:
            if config == self.config:
                return
            if self._active:
                self._finalize_locked(reason="reconfigured")
            self.config = config

    def start(
        self,
        *,
        episode_id: int,
        instruction: str,
        control_freq: int,
    ) -> int:
        with self._lock:
            self._finalize_locked(reason="next_reset")
            self._reset_episode_state()
            requested_episode_id = int(episode_id)
            self.episode_id = requested_episode_id
            self.instruction = str(instruction)
            self._control_freq = int(control_freq)
            if not self.enabled:
                return requested_episode_id
            self._finalization_complete = False
            if not np.isclose(self.config.fps, float(self._control_freq)):
                raise ValueError(
                    "raw_video_fps must equal control_freq so encoded duration "
                    f"matches the synchronized timeline, got {self.config.fps} "
                    f"!= {self._control_freq}"
                )

            safe_robot_id = "".join(
                ch if ch.isalnum() or ch in ("-", "_") else "_"
                for ch in self.robot_id
            )
            try:
                output_root = Path(self.config.output_dir)
                output_root.mkdir(parents=True, exist_ok=True)
                selected_episode_id = requested_episode_id
                while True:
                    episode_dir = (
                        output_root
                        / f"{safe_robot_id}_episode_{selected_episode_id:06d}"
                    )
                    try:
                        episode_dir.mkdir(exist_ok=False)
                        break
                    except FileExistsError:
                        selected_episode_id += 1
                if selected_episode_id != requested_episode_id:
                    LOGGER.warning(
                        "Raw video episode directory already exists; using "
                        "episode_id=%d instead of %d to preserve prior data",
                        selected_episode_id,
                        requested_episode_id,
                    )
                self.episode_id = selected_episode_id
                self.episode_dir = episode_dir
                self.video_path = self.episode_dir / "raw_video.mp4"
                self.metadata_path = self.episode_dir / "raw_video.json"
                # The encoded rollout timeline starts with the first completed
                # primitive action, not while reset is waiting for the policy.
                self._start_monotonic = None
                self._started_at_unix_sec = None
                self._active = True
                self._write_metadata_locked(complete=False)
            except Exception as exc:
                if self._active:
                    self._finalize_locked(reason="start_error", error=str(exc))
                else:
                    self._error = str(exc)
                raise RuntimeError(
                    f"Failed to start raw video recording in {self.episode_dir}: {exc}"
                ) from exc
            return int(self.episode_id)

    def prepare(self, observation: Mapping[str, Any]) -> None:
        """Open the writer from the reset observation without recording it."""
        with self._lock:
            if not self._active:
                return
            try:
                rgb = self._select_rgb_frame(observation)
                self._open_writer_locked(rgb)
                self._write_metadata_locked(complete=False)
            except Exception as exc:
                self._finalize_locked(reason="prepare_error", error=str(exc))
                raise RuntimeError(f"Failed to prepare raw video recording: {exc}") from exc

    def record(
        self,
        observation: Mapping[str, Any],
        *,
        sampled_monotonic: float | None = None,
        sampled_unix_sec: float | None = None,
    ) -> None:
        writer: Any | None = None
        rgb: np.ndarray | None = None
        frame_monotonic = 0.0
        frame_unix_sec = 0.0
        try:
            with self._lock:
                if not self._active:
                    return
                rgb = self._select_rgb_frame(observation)
                self._open_writer_locked(rgb)
                height, width = rgb.shape[:2]
                if self._frame_size != (width, height):
                    raise ValueError(
                        "Raw video frame size changed within an episode: "
                        f"expected {self._frame_size}, got {(width, height)}"
                    )
                frame_monotonic = (
                    time.monotonic()
                    if sampled_monotonic is None
                    else float(sampled_monotonic)
                )
                frame_unix_sec = (
                    time.time()
                    if sampled_unix_sec is None
                    else float(sampled_unix_sec)
                )
                if self._start_monotonic is None:
                    self._start_monotonic = frame_monotonic
                    self._started_at_unix_sec = frame_unix_sec
                writer = self._writer
            if writer is None or rgb is None:
                raise RuntimeError("Raw video writer is not initialized")

            # Native encoder I/O may block. Do not hold the recorder state lock,
            # so timeout/error paths can mark the episode incomplete and shut down.
            writer.write(rgb)

            with self._lock:
                if not self._active or writer is not self._writer:
                    raise RuntimeError("Raw video recorder changed during frame write")
                frame_index = len(self._frames)
                start_monotonic = (
                    frame_monotonic
                    if self._start_monotonic is None
                    else self._start_monotonic
                )
                self._frames.append(
                    {
                        "frame_index": frame_index,
                        "episode_elapsed_sec": round(
                            max(0.0, frame_monotonic - start_monotonic), 6
                        ),
                        "monotonic_sec": round(frame_monotonic, 6),
                        "unix_sec": round(frame_unix_sec, 6),
                    }
                )
                # Persist the first samples immediately for startup diagnostics,
                # then checkpoint periodically. Rewriting the full timestamp list
                # for every frame is quadratic I/O and can itself cause frame loss.
                if (
                    len(self._frames) <= 2
                    or self._last_metadata_checkpoint_monotonic is None
                    or frame_monotonic - self._last_metadata_checkpoint_monotonic
                    >= self._METADATA_CHECKPOINT_INTERVAL_SEC
                ):
                    self._write_metadata_locked(complete=False)
                    self._last_metadata_checkpoint_monotonic = frame_monotonic
        except Exception as exc:
            with self._lock:
                self._finalize_locked(reason="write_error", error=str(exc))
            raise RuntimeError(f"Failed to write raw video frame: {exc}") from exc

    def mark_incomplete(self, error: str) -> None:
        """Keep recording but make a missing synchronized sample explicit."""
        message = str(error).strip() or "synchronized rollout sample was lost"
        with self._lock:
            self._mark_incomplete_locked(message)

    def try_mark_incomplete(self, error: str) -> bool:
        """Best-effort integrity marker for timeout paths; never blocks shutdown."""
        message = str(error).strip() or "synchronized rollout sample was lost"
        if not self._lock.acquire(blocking=False):
            return False
        try:
            self._mark_incomplete_locked(message)
            return True
        finally:
            self._lock.release()

    def _mark_incomplete_locked(self, message: str) -> None:
        self._error = self._error or message
        if self._active:
            try:
                self._write_metadata_locked(complete=False)
                self._last_metadata_checkpoint_monotonic = time.monotonic()
            except Exception:  # noqa: BLE001 - preserve the integrity error.
                LOGGER.exception(
                    "Failed to checkpoint incomplete raw video metadata at %s",
                    self.metadata_path,
                )

    def finalize(self, *, reason: str = "service_close") -> dict[str, Any]:
        with self._lock:
            was_active = self._active
            self._finalize_locked(reason=reason)
            return self._status_locked(finalized=was_active)

    def status(self) -> dict[str, Any]:
        """Return recorder state without sealing or otherwise mutating it."""
        with self._lock:
            return self._status_locked(finalized=False)

    def _status_locked(self, *, finalized: bool) -> dict[str, Any]:
        pending = bool(self._active)
        return {
            "episode_id": self.episode_id,
            "finalized": bool(finalized),
            "pending": pending,
            "frame_count": len(self._frames),
            # ``None`` distinguishes an intentionally frozen but not yet
            # labeled/sealed episode from a failed finalization.
            "complete": None if pending else bool(self._finalization_complete),
            "video_path": (
                str(self.video_path.resolve())
                if self.video_path is not None
                else None
            ),
            "metadata_path": (
                str(self.metadata_path.resolve())
                if self.metadata_path is not None
                else None
            ),
            "error": self._error,
        }

    def _reset_episode_state(self) -> None:
        self._writer = None
        self._active = False
        self.episode_id = None
        self.instruction = None
        self.episode_dir = None
        self.video_path = None
        self.metadata_path = None
        self._control_freq = None
        self._frame_size = None
        self._start_monotonic = None
        self._started_at_unix_sec = None
        self._ended_at_unix_sec = None
        self._finalize_reason = None
        self._error = None
        self._finalization_complete = True
        self._frames = []
        self._last_metadata_checkpoint_monotonic = None

    def _select_rgb_frame(self, observation: Mapping[str, Any]) -> np.ndarray:
        image = observation.get(self.config.camera)
        if image is None:
            raise ValueError(
                f"Observation does not contain raw video camera {self.config.camera!r}"
            )
        return ensure_rgb_uint8_image(
            image,
            source_name=f"raw video camera {self.config.camera}",
        )

    def _cv2(self) -> Any:
        if self._cv2_module is None:
            import cv2  # type: ignore

            self._cv2_module = cv2
        return self._cv2_module

    def _open_writer_locked(self, rgb: np.ndarray) -> None:
        if self._writer is not None:
            return
        if self.video_path is None:
            raise RuntimeError("Raw video output path is not initialized")
        height, width = rgb.shape[:2]
        if self._writer_factory is not None:
            writer = self._writer_factory(
                self.video_path,
                fps=float(self.config.fps),
                frame_shape=rgb.shape,
            )
        elif self._cv2_module is not None:
            # Unit-test compatibility: the injected fake OpenCV backend accepts
            # BGR. Production never takes this branch.
            cv2 = self._cv2()
            fourcc = cv2.VideoWriter_fourcc(*"avc1")
            backend_writer = cv2.VideoWriter(
                str(self.video_path),
                fourcc,
                float(self.config.fps),
                (width, height),
            )
            is_opened = getattr(backend_writer, "isOpened", None)
            if callable(is_opened) and not is_opened():
                backend_writer.release()
                raise RuntimeError(
                    f"OpenCV could not open H.264 writer {self.video_path}"
                )

            class _InjectedWriterAdapter:
                def __init__(self, wrapped: Any):
                    self.wrapped = wrapped

                def write(self, frame_rgb: np.ndarray) -> None:
                    self.wrapped.write(np.ascontiguousarray(frame_rgb[..., ::-1]))

                def release(self) -> None:
                    self.wrapped.release()

            writer = _InjectedWriterAdapter(backend_writer)
        else:
            from oopsie_rollout import H264VideoWriter

            h264_writer = H264VideoWriter(
                self.video_path,
                fps=float(self.config.fps),
                frame_shape=rgb.shape,
            )

            class _H264WriterAdapter:
                def __init__(self, wrapped: Any):
                    self.wrapped = wrapped

                def write(self, frame_rgb: np.ndarray) -> None:
                    self.wrapped.append(frame_rgb)

                def release(self) -> None:
                    self.wrapped.close()

            writer = _H264WriterAdapter(h264_writer)
        self._writer = writer
        self._frame_size = (width, height)
        LOGGER.info(
            "Raw video recording started: %s (%sx%s @ %s FPS, camera=%s)",
            self.video_path,
            width,
            height,
            self.config.fps,
            self.config.camera,
        )

    def _finalize_locked(self, *, reason: str, error: str | None = None) -> None:
        if not self._active:
            return
        self._active = False
        self._ended_at_unix_sec = time.time()
        self._finalize_reason = reason
        if error is not None:
            self._error = error

        writer = self._writer
        self._writer = None
        if writer is not None:
            try:
                writer.release()
            except Exception as exc:  # noqa: BLE001 - retain metadata on shutdown.
                self._error = self._error or f"VideoWriter.release failed: {exc}"
                LOGGER.exception("Failed to release raw video writer")
        try:
            self._write_metadata_locked(complete=self._error is None)
        except Exception as exc:  # noqa: BLE001 - shutdown must still release the robot.
            metadata_error = f"Final metadata write failed: {exc}"
            self._error = self._error or metadata_error
            LOGGER.exception("Failed to finalize raw video metadata at %s", self.metadata_path)
            # A transient replacement failure may still allow us to preserve a
            # final, explicitly incomplete metadata record on a second write.
            try:
                self._write_metadata_locked(complete=False)
            except Exception:  # noqa: BLE001 - the original error is returned.
                LOGGER.exception(
                    "Failed to write incomplete raw video metadata at %s",
                    self.metadata_path,
                )
        self._finalization_complete = self._error is None
        LOGGER.info(
            "Raw video recording finalized: %s frames=%d reason=%s",
            self.video_path,
            len(self._frames),
            reason,
        )

    def _write_metadata_locked(self, *, complete: bool) -> None:
        if self.metadata_path is None:
            return
        effective_fps = None
        if len(self._frames) >= 2:
            first = float(self._frames[0]["monotonic_sec"])
            last = float(self._frames[-1]["monotonic_sec"])
            if last > first:
                effective_fps = (len(self._frames) - 1) / (last - first)
        width = self._frame_size[0] if self._frame_size is not None else None
        height = self._frame_size[1] if self._frame_size is not None else None
        payload = {
            "version": 1,
            "complete": bool(complete),
            "episode_id": self.episode_id,
            "robot_id": self.robot_id,
            "instruction": self.instruction,
            "camera": self.config.camera,
            "fps": float(self.config.fps),
            "control_freq": self._control_freq,
            "codec": self._CODEC,
            "video_path": (
                str(self.video_path.resolve()) if self.video_path is not None else None
            ),
            "width": width,
            "height": height,
            "frame_count": len(self._frames),
            "playable": bool(complete) and bool(self._frames) and self._error is None,
            "effective_fps": (
                round(effective_fps, 6) if effective_fps is not None else None
            ),
            "started_at_unix_sec": self._started_at_unix_sec,
            "ended_at_unix_sec": self._ended_at_unix_sec,
            "finalize_reason": self._finalize_reason,
            "error": self._error,
            "frames": self._frames,
        }
        temporary_path = self.metadata_path.with_name(
            f".{self.metadata_path.name}.tmp"
        )
        temporary_path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        os.replace(temporary_path, self.metadata_path)
@dataclass(frozen=True)
class _SynchronizedRolloutSample:
    observation: Mapping[str, Any]
    cartesian_state: np.ndarray
    joint_position: np.ndarray
    executed_absolute_target: np.ndarray
    sampled_monotonic: float
    sampled_unix_sec: float


class SynchronizedEpisodeRecorder:
    """Sample video, state and executed absolute action on one timeline.

    The action thread only publishes the most recently completed absolute
    target. A dedicated sampler reads cached cameras and robot feedback at
    ``control_freq`` and applies zero-order hold to that target. A separate
    writer performs all MP4/HDF5 I/O. Consequently camera waits and encoder
    backpressure never alter the robot command cadence.
    """

    _STOP = object()

    def __init__(
        self,
        *,
        robot_id: str,
        raw_video_recorder: EpisodeRawVideoRecorder,
        oopsie_config: OopsieRecordingConfig,
        sample_provider: Any,
    ) -> None:
        self.robot_id = str(robot_id)
        self.raw_video_recorder = raw_video_recorder
        self.oopsie_config = oopsie_config
        self._sample_provider = sample_provider
        self._condition = threading.Condition()
        self._active = False
        self._draining = False
        self._control_freq = 30
        self._period_sec = 1.0 / 30.0
        self._timeline_started_monotonic: float | None = None
        self._timeline_started_unix_sec: float | None = None
        self._stop_boundary_monotonic: float | None = None
        self._next_sample_index = 0
        self._latest_action: np.ndarray | None = None
        self._action_events: deque[tuple[float, np.ndarray]] = deque()
        self._queue: queue.Queue[Any] | None = None
        self._sampler_thread: threading.Thread | None = None
        self._writer_thread: threading.Thread | None = None
        self._oopsie_exporter: Any | None = None
        self._sampling_deadline_miss_count = 0
        self._max_sampling_lateness_sec = 0.0
        self._dropped_samples = 0
        self._raw_error: str | None = None
        self._oopsie_error: str | None = None
        self._last_result: dict[str, Any] | None = None

    @property
    def active(self) -> bool:
        with self._condition:
            return self._active or self._draining

    def set_raw_video_recorder(self, recorder: EpisodeRawVideoRecorder) -> None:
        if self.active:
            raise RuntimeError("Cannot replace raw video recorder during an episode")
        self.raw_video_recorder = recorder

    def configure_oopsie(self, config: OopsieRecordingConfig) -> None:
        if config == self.oopsie_config:
            return
        if self.active:
            self.finalize(reason="oopsie_reconfigured")
        self.oopsie_config = config

    def start(
        self,
        *,
        episode_id: int,
        instruction: str,
        control_freq: int,
        initial_observation: Mapping[str, Any],
    ) -> int:
        self.finalize(reason="next_reset")
        selected_episode_id = self.raw_video_recorder.start(
            episode_id=episode_id,
            instruction=instruction,
            control_freq=control_freq,
        )
        exporter: Any | None = None
        try:
            self.raw_video_recorder.prepare(initial_observation)
            exporter = self._make_oopsie_exporter(control_freq=control_freq)
            if exporter is not None:
                safe_robot_id = "".join(
                    ch if ch.isalnum() or ch in ("-", "_") else "_"
                    for ch in self.robot_id
                )
                exporter.start(
                    episode_id=f"{safe_robot_id}_episode_{selected_episode_id:06d}",
                    language_instruction=str(instruction),
                    timestamp=time.time(),
                )
                exporter.prepare(
                    main_image=initial_observation["main_image"],
                    wrist_image=initial_observation["wrist_image"],
                )
        except Exception:
            if exporter is not None:
                abort = getattr(exporter, "abort", None)
                if callable(abort):
                    abort("synchronized recorder start failed")
            self.raw_video_recorder.finalize(reason="start_error")
            raise

        if not self.raw_video_recorder.enabled and exporter is None:
            return int(selected_episode_id)

        with self._condition:
            self._control_freq = int(control_freq)
            self._period_sec = 1.0 / max(float(control_freq), 1.0)
            self._latest_action = None
            self._action_events.clear()
            self._timeline_started_monotonic = None
            self._timeline_started_unix_sec = None
            self._stop_boundary_monotonic = None
            self._next_sample_index = 0
            self._queue = queue.Queue(maxsize=int(self.oopsie_config.queue_size))
            self._oopsie_exporter = exporter
            self._sampling_deadline_miss_count = 0
            self._max_sampling_lateness_sec = 0.0
            self._dropped_samples = 0
            self._raw_error = None
            self._oopsie_error = None
            self._last_result = None
            self._active = True
            self._draining = False
            self._sampler_thread = threading.Thread(
                target=self._sample_loop,
                name=f"rollout-sampler-{self.robot_id}",
                daemon=True,
            )
            self._writer_thread = threading.Thread(
                target=self._writer_loop,
                name=f"rollout-writer-{self.robot_id}",
                daemon=True,
            )
            sampler = self._sampler_thread
            writer = self._writer_thread
        writer.start()
        sampler.start()
        return int(selected_episode_id)

    def begin_action_batch(self) -> None:
        """Compatibility no-op; fixed-rate sampling continues during motion."""

    def end_action_batch(self) -> None:
        """Compatibility no-op; fixed-rate sampling continues during motion."""

    def note_action(
        self,
        *,
        executed_absolute_target: Sequence[float],
    ) -> None:
        """Publish one successfully executed primitive without blocking control."""
        with self._condition:
            if not self._active or self._draining:
                return
        target = np.asarray(executed_absolute_target, dtype=np.float32).reshape(-1)
        if target.shape != (7,) or not np.all(np.isfinite(target)):
            raise ValueError(
                "executed_absolute_target must be a finite 7D absolute target"
            )
        with self._condition:
            if not self._active:
                return
            completed_monotonic = time.monotonic()
            completed_unix_sec = time.time()
            self._latest_action = target.copy()
            if self._timeline_started_monotonic is None:
                # Capture both clocks together so scheduled samples have a
                # stable wall-clock projection without consulting time.time()
                # again for every frame.
                self._timeline_started_monotonic = completed_monotonic
                self._timeline_started_unix_sec = completed_unix_sec
            self._action_events.append((completed_monotonic, target.copy()))
            self._condition.notify_all()

    def request_stop(self, *, t_end: float | None = None) -> None:
        """Freeze the first observed episode boundary without sealing sinks yet."""
        boundary = time.monotonic() if t_end is None else float(t_end)
        with self._condition:
            if (
                not self._active
                or self._draining
                or self._stop_boundary_monotonic is not None
            ):
                return
            self._stop_boundary_monotonic = boundary
            # Enter DRAINING: reject subsequent action events and make the
            # sampler emit only ticks strictly before this first boundary.
            self._active = False
            self._draining = True
            self._condition.notify_all()

    def pending_status(self) -> dict[str, Any]:
        """Describe a frozen episode without closing its video/HDF5 sinks."""
        raw_status = self.raw_video_recorder.status()
        with self._condition:
            exporter = self._oopsie_exporter
            oopsie_status = None
            if exporter is not None:
                oopsie_status = {
                    "complete": None,
                    "pending": bool(getattr(exporter, "active", False)),
                    "sample_count": int(getattr(exporter, "sample_count", 0)),
                }
            return {
                "raw_video": raw_status,
                "oopsie": oopsie_status,
                "dropped_samples": int(self._dropped_samples),
                "sampling_deadline_miss_count": int(
                    self._sampling_deadline_miss_count
                ),
                "max_sampling_lateness_sec": float(
                    self._max_sampling_lateness_sec
                ),
                "raw_error": self._raw_error,
                "oopsie_error": self._oopsie_error,
            }

    def wait_for_sampler_boundary(self) -> None:
        """Ensure no state/camera sampling can overlap the subsequent home motion."""
        with self._condition:
            sampler = self._sampler_thread
        if sampler is not None:
            sampler.join(timeout=5.0)
            if sampler.is_alive():
                message = "sampler thread did not drain before robot reset"
                self._mark_sample_loss(message, nonblocking=True)
                raise RuntimeError(message)

    def finalize(
        self,
        *,
        reason: str,
        success: bool | None = None,
    ) -> dict[str, Any]:
        with self._condition:
            raw_active = self.raw_video_recorder.active
            exporter_active = bool(
                self._oopsie_exporter is not None
                and getattr(self._oopsie_exporter, "active", False)
            )
            needs_recheck = self._active or self._draining or raw_active or exporter_active
            if not needs_recheck:
                if self._last_result is not None:
                    result = dict(self._last_result)
                    raw = dict(result["raw_video"])
                    raw["finalized"] = False
                    result["raw_video"] = raw
                    return result
                return {
                    "raw_video": self.raw_video_recorder.finalize(reason=reason),
                    "oopsie": None,
                    "dropped_samples": 0,
                    "sampling_deadline_miss_count": 0,
                    "max_sampling_lateness_sec": 0.0,
                }
            # Let the sampler emit every fixed-rate tick that was due when the
            # episode ended. This prevents a reset/finalize race from dropping
            # the final portion of a video.
            if self._stop_boundary_monotonic is None:
                self._stop_boundary_monotonic = time.monotonic()
            self._active = False
            self._draining = True
            self._condition.notify_all()
            sampler = self._sampler_thread
            writer = self._writer_thread
            sample_queue = self._queue

        if sampler is not None:
            sampler.join(timeout=5.0)
            if sampler.is_alive():
                self._mark_sample_loss("sampler thread did not stop", nonblocking=True)
        if sample_queue is not None:
            # The sampler has stopped, so a blocking put cannot race with new
            # producers.  Let the writer drain before sealing either format.
            try:
                sample_queue.put(self._STOP, timeout=30.0)
            except queue.Full as exc:
                message = "rollout writer queue did not drain during finalization"
                self._mark_sample_loss(message, nonblocking=True)
                raise RuntimeError(message) from exc
        if writer is not None:
            writer.join(timeout=30.0)
            if writer.is_alive():
                message = "rollout writer thread did not stop; sinks were not finalized"
                self._mark_sample_loss(message, nonblocking=True)
                # A concurrent VideoWriter.release/HDF5 publish can corrupt the
                # episode. Leave it active so a later idempotent finalize can retry.
                raise RuntimeError(message)

        if self._sampling_deadline_miss_count:
            LOGGER.warning(
                "Fixed-rate rollout sampler missed %s deadline(s); "
                "max_lateness_sec=%.6f. No samples were dropped; recording "
                "publication will continue with this timing diagnostic.",
                self._sampling_deadline_miss_count,
                self._max_sampling_lateness_sec,
            )

        raw_result = self.raw_video_recorder.finalize(reason=reason)
        raw_frame_count = int(raw_result.get("frame_count", 0))
        exporter_sample_count = (
            int(getattr(self._oopsie_exporter, "sample_count", raw_frame_count))
            if self._oopsie_exporter is not None
            else raw_frame_count
        )
        if (
            self.raw_video_recorder.enabled
            and self._oopsie_exporter is not None
            and raw_frame_count != exporter_sample_count
        ):
            self._oopsie_error = self._oopsie_error or (
                "synchronized sink count mismatch: "
                f"raw_video={raw_frame_count}, oopsie={exporter_sample_count}"
            )
        oopsie_result = self._finalize_oopsie(reason=reason, success=success)
        result = {
            "raw_video": raw_result,
            "oopsie": oopsie_result,
            "dropped_samples": int(self._dropped_samples),
            "sampling_deadline_miss_count": int(
                self._sampling_deadline_miss_count
            ),
            "max_sampling_lateness_sec": float(
                self._max_sampling_lateness_sec
            ),
            "raw_error": self._raw_error,
            "oopsie_error": self._oopsie_error,
        }
        with self._condition:
            self._latest_action = None
            self._action_events.clear()
            self._timeline_started_monotonic = None
            self._timeline_started_unix_sec = None
            self._stop_boundary_monotonic = None
            self._next_sample_index = 0
            self._queue = None
            self._sampler_thread = None
            self._writer_thread = None
            self._oopsie_exporter = None
            self._sampling_deadline_miss_count = 0
            self._max_sampling_lateness_sec = 0.0
            self._draining = False
            self._last_result = dict(result)
        return result

    def _make_oopsie_exporter(self, *, control_freq: int) -> Any | None:
        config = self.oopsie_config
        if not config.enabled:
            return None
        try:
            from oopsie_rollout import OopsieRolloutConfig, OopsieRolloutExporter
        except ImportError as exc:
            raise RuntimeError(
                "Oopsie recording requires h5py and imageio-ffmpeg in the pyarx "
                "environment. Install `h5py imageio-ffmpeg`."
            ) from exc
        exporter_config = OopsieRolloutConfig(
            output_dir=config.output_dir,
            lab_id=config.lab_id,
            operator_name=config.operator_name,
            policy_name=config.policy_name,
            robot_name=config.robot_name,
            gripper_name=config.gripper_name,
            control_freq=int(control_freq),
            joint_names=tuple(f"joint_{index}" for index in range(1, 7)),
            camera_names=("main_image", "wrist_image"),
            controller="cartesian_position",
        )
        return OopsieRolloutExporter(exporter_config)

    def select_available_episode_id(self, requested_episode_id: int) -> int:
        """Choose one ID unused by every enabled recording sink."""
        selected = int(requested_episode_id)
        safe_robot_id = "".join(
            ch if ch.isalnum() or ch in ("-", "_") else "_"
            for ch in self.robot_id
        )
        requested = selected
        while True:
            conflicts: list[Path] = []
            raw_config = self.raw_video_recorder.config
            if raw_config.enabled:
                raw_dir = (
                    Path(raw_config.output_dir)
                    / f"{safe_robot_id}_episode_{selected:06d}"
                )
                if raw_dir.exists():
                    conflicts.append(raw_dir)
            if self.oopsie_config.enabled:
                stem = f"{safe_robot_id}_episode_{selected:06d}"
                root = Path(self.oopsie_config.output_dir)
                candidates = [
                    root / f"{stem}.h5",
                    operator_label_output_dir(self.oopsie_config.output_dir)
                    / f"{stem}.label.json",
                ] + [
                    root / f"{stem}_{camera}.mp4"
                    for camera in ("main_image", "wrist_image")
                ]
                conflicts.extend(path for path in candidates if path.exists())
            if not conflicts:
                if selected != requested:
                    LOGGER.warning(
                        "Recording output for episode_id=%d already exists; using "
                        "episode_id=%d to preserve prior data",
                        requested,
                        selected,
                    )
                return selected
            selected += 1

    def _sample_loop(self) -> None:
        while True:
            with self._condition:
                while self._active and self._latest_action is None:
                    self._condition.wait(timeout=0.5)
                timeline_start = self._timeline_started_monotonic
                timeline_start_unix = self._timeline_started_unix_sec
                if (
                    timeline_start is None
                    or timeline_start_unix is None
                    or not self._action_events
                ):
                    return

                sample_index = self._next_sample_index
                deadline = timeline_start + sample_index * self._period_sec
                if self._active:
                    remaining = deadline - time.monotonic()
                    if remaining > 0.0:
                        self._condition.wait(timeout=remaining)
                        continue
                else:
                    stop_boundary = self._stop_boundary_monotonic
                    if stop_boundary is None or (
                        sample_index > 0 and deadline >= stop_boundary - 1e-9
                    ):
                        return

                # Reserve the timestamp before taking the snapshot. If state
                # sampling is briefly late, subsequent iterations catch up on
                # the same absolute 30 Hz grid instead of silently deleting
                # time or changing the encoded playback speed.
                self._next_sample_index += 1
                while (
                    len(self._action_events) > 1
                    and self._action_events[1][0] <= deadline
                ):
                    self._action_events.popleft()
                target_copy = self._action_events[0][1].copy()
                sampled_unix_sec = (
                    timeline_start_unix + sample_index * self._period_sec
                )

            if sample_index >= self._control_freq * 600:
                self._mark_sample_loss(
                    "rollout exceeded Oopsie's 600 second episode limit"
                )
                return
            lateness_sec = time.monotonic() - deadline
            if lateness_sec > self._period_sec + 1e-6:
                with self._condition:
                    self._sampling_deadline_miss_count += 1
                    self._max_sampling_lateness_sec = max(
                        self._max_sampling_lateness_sec,
                        lateness_sec,
                    )
            self._capture_and_enqueue(
                target=target_copy,
                sampled_monotonic=deadline,
                sampled_unix_sec=sampled_unix_sec,
            )

    def _capture_and_enqueue(
        self,
        *,
        target: np.ndarray,
        sampled_monotonic: float,
        sampled_unix_sec: float,
    ) -> None:
        try:
            resolved_sample_data = self._sample_provider(None)
            normalized = resolved_sample_data["observation"]
            cartesian_state = np.asarray(
                resolved_sample_data["cartesian_state"],
                dtype=np.float32,
            ).reshape(-1)
            joint_position = np.asarray(
                resolved_sample_data["joint_position"],
                dtype=np.float32,
            ).reshape(-1)
            if cartesian_state.shape != (7,):
                raise ValueError(
                    f"rollout cartesian state must be 7D, got {cartesian_state.shape}"
                )
            if joint_position.shape == (7,):
                joint_position = joint_position[:-1]
            if joint_position.shape != (6,):
                raise ValueError(
                    f"rollout joint state must be 6D, got {joint_position.shape}"
                )
            sample = _SynchronizedRolloutSample(
                observation={
                    "main_image": np.asarray(normalized["main_image"]).copy(),
                    "wrist_image": np.asarray(normalized["wrist_image"]).copy(),
                },
                cartesian_state=cartesian_state.copy(),
                joint_position=joint_position.copy(),
                executed_absolute_target=target.copy(),
                sampled_monotonic=float(sampled_monotonic),
                sampled_unix_sec=float(sampled_unix_sec),
            )
        except Exception as exc:  # noqa: BLE001 - sampling must not kill robot RPC.
            self._mark_sample_loss(f"synchronized sample capture failed: {exc}")
            LOGGER.exception("Synchronized rollout sample capture failed")
            return

        with self._condition:
            sample_queue = self._queue
            if sample_queue is None:
                return
        try:
            sample_queue.put_nowait(sample)
        except queue.Full:
            message = "rollout writer queue overflow; one synchronized sample was dropped"
            self._mark_sample_loss(message)
            LOGGER.error(message)

    def _mark_sample_loss(self, message: str, *, nonblocking: bool = False) -> None:
        self._dropped_samples += 1
        self._oopsie_error = self._oopsie_error or str(message)
        marker_name = "try_mark_incomplete" if nonblocking else "mark_incomplete"
        marker = getattr(self.raw_video_recorder, marker_name, None)
        if callable(marker):
            marker(str(message))

    def _writer_loop(self) -> None:
        sample_queue = self._queue
        if sample_queue is None:
            return
        while True:
            item = sample_queue.get()
            try:
                if item is self._STOP:
                    return
                try:
                    self._write_sample(item)
                except Exception:  # noqa: BLE001 - surface via recorder status.
                    LOGGER.exception("Synchronized rollout writer failed")
            finally:
                sample_queue.task_done()

    def _write_sample(self, sample: _SynchronizedRolloutSample) -> None:
        try:
            self.raw_video_recorder.record(
                sample.observation,
                sampled_monotonic=sample.sampled_monotonic,
                sampled_unix_sec=sample.sampled_unix_sec,
            )
        except Exception as exc:  # noqa: BLE001 - keep the Oopsie sink alive.
            self._raw_error = self._raw_error or str(exc)
            LOGGER.exception("Raw rollout video writer failed")
        exporter = self._oopsie_exporter
        if exporter is not None and self._oopsie_error is None:
            try:
                exporter.record_sample(
                    main_image=sample.observation["main_image"],
                    wrist_image=sample.observation["wrist_image"],
                    cartesian_state=sample.cartesian_state,
                    joint_position=sample.joint_position,
                    executed_absolute_target=sample.executed_absolute_target,
                )
            except Exception as exc:  # noqa: BLE001 - preserve robot control.
                self._oopsie_error = f"Oopsie sample write failed: {exc}"
                LOGGER.exception("Oopsie rollout writer failed")

    def _finalize_oopsie(
        self,
        *,
        reason: str,
        success: bool | None,
    ) -> dict[str, Any] | None:
        exporter = self._oopsie_exporter
        if exporter is None:
            return None
        if success is None:
            message = (
                "Oopsie episode has no explicit human success/failure label; "
                "discarding it instead of publishing a dataset that fails upload validation"
            )
            abort = getattr(exporter, "abort", None)
            if callable(abort):
                abort(message)
            self._oopsie_error = self._oopsie_error or message
            LOGGER.error(message)
            return {"complete": False, "error": message, "dropped_samples": 0}
        if self._oopsie_error is not None or self._dropped_samples:
            abort = getattr(exporter, "abort", None)
            if callable(abort):
                abort(
                    self._oopsie_error
                    or f"{self._dropped_samples} synchronized sample(s) dropped"
                )
            LOGGER.error(
                "Oopsie episode publication aborted: %s",
                self._oopsie_error
                or f"{self._dropped_samples} synchronized sample(s) dropped",
            )
            return {
                "complete": False,
                "error": self._oopsie_error,
                "dropped_samples": int(self._dropped_samples),
            }
        try:
            kwargs: dict[str, Any] = {}
            if success is not None:
                kwargs.update(
                    {
                        "success": bool(success),
                        "annotator_name": self.oopsie_config.operator_name,
                        "outcome": "success" if success else "failure",
                    }
                )
            result = exporter.finalize(**kwargs)
            if isinstance(result, Mapping):
                return dict(result)
            return {"complete": True, "result": result, "reason": reason}
        except Exception as exc:  # noqa: BLE001 - finalization is reported to caller.
            self._oopsie_error = f"Oopsie finalize failed: {exc}"
            LOGGER.exception("Oopsie rollout finalization failed")
            return {"complete": False, "error": self._oopsie_error}

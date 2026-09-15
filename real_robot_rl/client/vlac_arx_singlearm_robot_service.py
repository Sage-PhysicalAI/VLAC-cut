#!/usr/bin/env python3
"""VLAC ARX single-arm robot ZMQ service.

This process runs next to one ARX single-arm robot and exposes the
health/reset/observe/step protocol described in
vlac_arx_singlearm_robot_service_requirements.md.

The implementation intentionally does not import from third_party. It uses the
project-local bimanual ARX extension for robot control.
"""

from __future__ import annotations

import argparse
import importlib
import json
import logging
import os
import select
import sys
import termios
import threading
import time
from dataclasses import dataclass, replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import zmq

from rollout_recording import (
    EpisodeRawVideoRecorder,
    OopsieRecordingConfig,
    RawVideoConfig,
    SynchronizedEpisodeRecorder,
    ensure_rgb_uint8_image,
)
from operator_episode_control import (
    OperatorLabelStore,
    PendingEpisodeFinalize as _PendingEpisodeFinalize,
)
from arx_robot_controller import (
    CHUNK_ACTION_MODES,
    DEFAULT_CHUNK_ACTION_MODE,
    DEFAULT_INSTRUCTION,
    CapturedCameraFrame,
    DryRunRobotController,
    MotionSmoother,
    PortableARXRobotController,
    _CameraCaptureWorker,
    validate_chunk_action_mode,
)
from rpc_codec import (
    DEFAULT_RPC_CODEC,
    MAX_RPC_MESSAGE_BYTES,
    RPC_CODECS,
    decode_message,
    encode_message,
)


LOGGER = logging.getLogger("vlac_arx_singlearm_service")


def ok(result: Any) -> dict[str, Any]:
    return {"ok": True, "result": result}


def err(message: Any) -> dict[str, Any]:
    return {"ok": False, "error": str(message)}


def _load_structured_text(text: str) -> Any:
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    try:
        import yaml  # type: ignore
    except ImportError as exc:
        raise ValueError("Input is not valid JSON and PyYAML is not installed for YAML parsing") from exc

    return yaml.safe_load(text)


def load_mapping(value: str | None, *, default: Mapping[str, Any] | None = None) -> dict[str, Any]:
    if value is None:
        return dict(default or {})

    path = Path(value[1:] if value.startswith("@") else value)
    if path.exists():
        data = _load_structured_text(path.read_text(encoding="utf-8"))
    else:
        data = _load_structured_text(value)

    if data is None:
        return {}
    if not isinstance(data, dict):
        raise ValueError(f"Expected a mapping, got {type(data).__name__}")
    return data


def import_object(spec: str) -> Any:
    if ":" in spec:
        module_name, object_name = spec.split(":", 1)
    else:
        module_name, object_name = spec.rsplit(".", 1)
    module = importlib.import_module(module_name)
    return getattr(module, object_name)




def flatten_state(state: Any, *, expected_dim: int) -> np.ndarray:
    arr = np.asarray(state, dtype=np.float32)
    while arr.ndim > 1 and arr.shape[0] == 1:
        arr = arr[0]
    arr = arr.reshape(-1)
    if arr.shape[0] != expected_dim:
        raise ValueError(f"Expected {expected_dim}D state, got shape {arr.shape}")
    return arr


def _labeled_preview_panel(rgb: np.ndarray, label: str) -> np.ndarray:
    import cv2  # type: ignore

    image = ensure_rgb_uint8_image(rgb, source_name=label)
    bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    label_bar = np.full((36, bgr.shape[1], 3), 32, dtype=np.uint8)
    cv2.putText(label_bar, label, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2, cv2.LINE_AA)
    return np.vstack([label_bar, bgr])


def render_camera_preview(
    service: "VLACARXSingleArmService",
    *,
    preview_path: str,
    main_label: str,
    wrist_label: str,
) -> None:
    if not preview_path:
        return

    import cv2  # type: ignore

    observation = service.observe()["observation"]
    main_panel = _labeled_preview_panel(observation["main_image"], f"main_image: {main_label}")
    wrist_panel = _labeled_preview_panel(observation["wrist_image"], f"wrist_image: {wrist_label}")

    target_h = max(main_panel.shape[0], wrist_panel.shape[0])
    panels = []
    for panel in (main_panel, wrist_panel):
        if panel.shape[0] < target_h:
            pad = np.full((target_h - panel.shape[0], panel.shape[1], 3), 32, dtype=np.uint8)
            panel = np.vstack([panel, pad])
        panels.append(panel)

    separator = np.full((target_h, 8, 3), 220, dtype=np.uint8)
    preview = np.hstack([panels[0], separator, panels[1]])
    path = Path(preview_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), preview):
        raise RuntimeError(f"Failed to write camera preview to {path}")
    LOGGER.info("Rendered camera preview to %s", path)


def extract_instruction(raw_obs: Mapping[str, Any], fallback: str) -> str:
    for key in ("instruction", "instruct"):
        value = raw_obs.get(key)
        if value:
            return str(value)

    task_descriptions = raw_obs.get("task_descriptions")
    if isinstance(task_descriptions, Sequence) and not isinstance(task_descriptions, (str, bytes)):
        if task_descriptions:
            return str(task_descriptions[0])

    task = raw_obs.get("task")
    if task:
        return str(task)

    if not fallback:
        raise ValueError("Observation has no instruction/instruct/task_descriptions and no fallback instruction")
    return fallback


@dataclass(frozen=True)
class ObservationConfig:
    main_camera: str = "front"
    wrist_camera: str = "wrist"
    expected_state_dim: int = 7
    input_bgr: bool = False


class ObservationAdapter:
    def __init__(self, config: ObservationConfig):
        self.config = config

    def normalize(self, raw_obs: Mapping[str, Any], *, fallback_instruction: str) -> dict[str, Any]:
        main_image = self._extract_main_image(raw_obs)
        wrist_image = self._extract_wrist_image(raw_obs)

        state_value = raw_obs.get("state")
        if state_value is None:
            state_value = raw_obs.get("states")
        if state_value is None:
            state_value = raw_obs.get("endpose_state")
        if state_value is None:
            raise ValueError("Observation is missing state/states/endpose_state")

        return {
            "main_image": main_image,
            "wrist_image": wrist_image,
            "state": flatten_state(state_value, expected_dim=self.config.expected_state_dim),
            "instruction": extract_instruction(raw_obs, fallback_instruction),
        }

    def _extract_main_image(self, raw_obs: Mapping[str, Any]) -> np.ndarray:
        candidates = (
            "main_image",
            "full_image",
            self.config.main_camera,
            f"rgb.{self.config.main_camera}",
            "rgb.front",
        )
        image = self._first_present(raw_obs, candidates)
        if image is None and isinstance(raw_obs.get("rgb"), Mapping):
            rgb = raw_obs["rgb"]
            image = self._first_present(rgb, (self.config.main_camera, "front"))
        if image is None:
            raise ValueError(f"Observation is missing main image camera '{self.config.main_camera}'")
        return ensure_rgb_uint8_image(image, source_name="main_image", input_bgr=self.config.input_bgr)

    def _extract_wrist_image(self, raw_obs: Mapping[str, Any]) -> np.ndarray:
        wrist_image = raw_obs.get("wrist_image")
        if wrist_image is not None:
            return ensure_rgb_uint8_image(wrist_image, source_name="wrist_image", input_bgr=self.config.input_bgr)

        wrist_images = raw_obs.get("wrist_images")
        if wrist_images is not None:
            return self._normalize_single_wrist_image(wrist_images)

        rgb = raw_obs.get("rgb")
        camera_name = self.config.wrist_camera
        image = self._first_present(raw_obs, (camera_name, f"rgb.{camera_name}", "rgb.wrist"))
        if image is None and isinstance(rgb, Mapping):
            image = rgb.get(camera_name)
            if image is None:
                image = rgb.get("wrist")
        if image is None:
            raise ValueError(f"Observation has no wrist image for camera '{camera_name}'")
        return ensure_rgb_uint8_image(
            image,
            source_name=f"wrist image '{camera_name}'",
            input_bgr=self.config.input_bgr,
        )

    def _normalize_single_wrist_image(self, value: Any) -> np.ndarray:
        if isinstance(value, np.ndarray):
            arr = value
            if arr.ndim == 3:
                return ensure_rgb_uint8_image(arr, source_name="wrist_image", input_bgr=self.config.input_bgr)
            if arr.ndim == 4:
                if arr.shape[0] != 1:
                    raise ValueError(f"wrist_images must contain exactly one image, got shape {arr.shape}")
                return ensure_rgb_uint8_image(arr[0], source_name="wrist_image", input_bgr=self.config.input_bgr)
        if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
            if len(value) != 1:
                raise ValueError(f"wrist_images must contain exactly one image, got {len(value)}")
            return ensure_rgb_uint8_image(value[0], source_name="wrist_image", input_bgr=self.config.input_bgr)
        raise ValueError(f"wrist_image must be an image, got {type(value).__name__}")

    @staticmethod
    def _first_present(mapping: Mapping[str, Any], keys: Sequence[str]) -> Any:
        for key in keys:
            if key and key in mapping and mapping[key] is not None:
                return mapping[key]
        return None


@dataclass(frozen=True)
class ActionConfig:
    expected_action_dim: int = 7
    control_mode: str = "pose"


class ActionAdapter:
    def __init__(self, config: ActionConfig):
        if config.control_mode not in ("pose", "absolute_joint"):
            raise ValueError(f"Unsupported control_mode: {config.control_mode}")
        self.config = config

    def normalize(self, action: Any) -> list[float]:
        arr = np.asarray(action, dtype=np.float32).reshape(-1)
        if arr.shape[0] != self.config.expected_action_dim:
            raise ValueError(f"Expected {self.config.expected_action_dim}D action, got shape {arr.shape}")
        if not np.all(np.isfinite(arr)):
            raise ValueError("Action contains NaN or Inf")
        return arr.astype(np.float32).tolist()


@dataclass(frozen=True)
class RTCConfig:
    inference_delay: int = 4
    execute_horizon: int = 6

    def __post_init__(self) -> None:
        if self.inference_delay < 0:
            raise ValueError(f"rtc_inference_delay must be >= 0, got {self.inference_delay}")
        if self.execute_horizon < 1:
            raise ValueError(f"rtc_execute_horizon must be >= 1, got {self.execute_horizon}")
        if self.execute_horizon < self.inference_delay:
            raise ValueError(
                "rtc_execute_horizon must be >= rtc_inference_delay, got "
                f"{self.execute_horizon} < {self.inference_delay}"
            )


@dataclass(frozen=True)
class ResetUserConfirmationConfig:
    required: bool = False
    timeout_sec: float = 1200.0
    prompt: str | None = None

    def __post_init__(self) -> None:
        if not np.isfinite(self.timeout_sec) or self.timeout_sec < 0.0:
            raise ValueError(
                "reset_user_confirmation_timeout_sec must be finite and >= 0, "
                f"got {self.timeout_sec}"
            )


def _stdin_fileno() -> int | None:
    try:
        return sys.stdin.fileno()
    except (AttributeError, OSError, ValueError):
        return None


def _discard_pending_stdin_input() -> None:
    fd = _stdin_fileno()
    if fd is None or not sys.stdin.isatty():
        return
    try:
        termios.tcflush(fd, termios.TCIFLUSH)
    except (OSError, termios.error):
        LOGGER.debug("Could not discard pending terminal input", exc_info=True)


def _read_stdin_line_with_timeout(timeout_sec: float) -> str | None:
    select_timeout = None if timeout_sec == 0.0 else timeout_sec
    fd = _stdin_fileno()
    source = sys.stdin if fd is None else fd
    ready, _, _ = select.select([source], [], [], select_timeout)
    if not ready:
        return None
    if fd is None:
        return sys.stdin.readline()
    data = os.read(fd, 4096)
    return data.decode(sys.stdin.encoding or "utf-8", errors="replace")


@dataclass(frozen=True)
class VideoRewardConfig:
    enabled: bool = False
    sample_hz: float = 2.0
    output_dir: str = "logs/vlm_reward_episodes"
    camera: str = "main_image"

    def __post_init__(self) -> None:
        if self.sample_hz <= 0.0:
            raise ValueError(f"video_reward_sample_hz must be > 0, got {self.sample_hz}")
        if not self.output_dir:
            raise ValueError("video_reward_output_dir must not be empty")
        if self.camera not in ("main_image", "wrist_image"):
            raise ValueError(
                "video_reward_camera must be 'main_image' or 'wrist_image', "
                f"got {self.camera!r}"
            )


class EpisodeVideoRecorder:
    def __init__(self, config: VideoRewardConfig, *, robot_id: str):
        self.config = config
        self.robot_id = robot_id
        self.episode_id: int | None = None
        self.instruction: str | None = None
        self.episode_dir: Path | None = None
        self.frames_dir: Path | None = None
        self.manifest_path: Path | None = None
        self._start_monotonic: float | None = None
        self._started_at_unix_sec: float | None = None
        self._last_sample_time: float | None = None
        self._last_exported_frame_count = 0
        self._frames: list[dict[str, Any]] = []
        self._chunks: list[dict[str, Any]] = []

    @property
    def enabled(self) -> bool:
        return bool(self.config.enabled)

    def configure(self, config: VideoRewardConfig) -> None:
        if self.config.enabled and not config.enabled:
            self.finalize()
        self.config = config

    def start(self, *, episode_id: int, instruction: str) -> None:
        self.finalize()
        self.episode_id = int(episode_id)
        self.instruction = instruction
        self._start_monotonic = time.monotonic()
        self._started_at_unix_sec = time.time()
        self._last_sample_time = None
        self._last_exported_frame_count = 0
        self._frames = []
        self._chunks = []
        if not self.enabled:
            return

        safe_robot_id = "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in self.robot_id)
        self.episode_dir = Path(self.config.output_dir) / f"{safe_robot_id}_episode_{self.episode_id:06d}"
        self.frames_dir = self.episode_dir / "frames"
        self.frames_dir.mkdir(parents=True, exist_ok=True)
        self.manifest_path = self.episode_dir / "manifest.json"
        self._write_manifest(complete=False)

    def episode_time(self) -> float:
        if self._start_monotonic is None:
            return 0.0
        return max(0.0, time.monotonic() - self._start_monotonic)

    def maybe_sample(self, observation: Mapping[str, Any], *, force: bool = False) -> None:
        if not self.enabled or self.frames_dir is None:
            return
        timestamp_sec = self.episode_time()
        min_interval = 1.0 / float(self.config.sample_hz)
        if (
            not force
            and self._last_sample_time is not None
            and timestamp_sec < self._last_sample_time + min_interval - 1e-6
        ):
            return

        image = observation.get(self.config.camera)
        if image is None:
            raise ValueError(f"Observation does not contain video reward camera {self.config.camera!r}")
        frame_index = len(self._frames)
        frame_path = self.frames_dir / f"frame_{frame_index:06d}.jpg"
        self._write_jpeg(frame_path, image)
        self._frames.append(
            {
                "frame_index": frame_index,
                "timestamp_sec": round(timestamp_sec, 6),
                "camera": self.config.camera,
                "path": str(frame_path.resolve()),
            }
        )
        self._last_sample_time = timestamp_sec
        self._write_manifest(complete=False)

    def record_chunk(
        self,
        *,
        chunk_index: int,
        timestamp_start_sec: float,
        timestamp_end_sec: float,
        chunk_size: int,
        executed_count: int,
    ) -> None:
        if not self.enabled:
            return
        self._chunks.append(
            {
                "chunk_index": int(chunk_index),
                "timestamp_start_sec": round(float(timestamp_start_sec), 6),
                "timestamp_end_sec": round(float(timestamp_end_sec), 6),
                "chunk_size": int(chunk_size),
                "executed_count": int(executed_count),
            }
        )
        self._write_manifest(complete=False)

    def trace(
        self,
        *,
        chunk: Mapping[str, Any] | None = None,
        include_frames: bool = False,
    ) -> dict[str, Any]:
        trace = {
            "enabled": self.enabled,
            "episode_id": self.episode_id,
            "robot_id": self.robot_id,
            "sample_hz": float(self.config.sample_hz),
            "camera": self.config.camera,
            "manifest_path": str(self.manifest_path.resolve()) if self.manifest_path is not None else None,
            "video_path": None,
            "frame_count": len(self._frames),
            "chunk_count": len(self._chunks),
            "chunk": dict(chunk) if chunk is not None else None,
        }
        if include_frames:
            trace["frames"] = self._export_new_frames()
        return trace

    def _export_new_frames(self) -> list[dict[str, Any]]:
        if not self.enabled:
            return []
        frames = []
        for frame in self._frames[self._last_exported_frame_count :]:
            frame_path = Path(str(frame["path"]))
            exported = {
                key: value
                for key, value in frame.items()
                if key != "path"
            }
            exported["source_path"] = str(frame_path)
            exported["jpeg_bytes"] = frame_path.read_bytes()
            frames.append(exported)
        self._last_exported_frame_count = len(self._frames)
        return frames

    def finalize(self) -> None:
        if self.enabled and self.manifest_path is not None:
            self._write_manifest(complete=True)

    def _write_manifest(self, *, complete: bool) -> None:
        if self.manifest_path is None:
            return
        manifest = {
            "version": 1,
            "complete": bool(complete),
            "episode_id": self.episode_id,
            "robot_id": self.robot_id,
            "instruction": self.instruction,
            "sample_hz": float(self.config.sample_hz),
            "camera": self.config.camera,
            "started_at_unix_sec": self._started_at_unix_sec,
            "frames": self._frames,
            "chunks": self._chunks,
        }
        self.manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    @staticmethod
    def _write_jpeg(path: Path, image: Any) -> None:
        rgb = ensure_rgb_uint8_image(image, source_name=str(path))
        try:
            from PIL import Image  # type: ignore

            Image.fromarray(rgb).save(path, quality=95)
            return
        except ImportError:
            pass

        import cv2  # type: ignore

        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        if not cv2.imwrite(str(path), bgr):
            raise RuntimeError(f"Failed to write video reward frame to {path}")


class TaskStatus:
    """Default task-status provider.

    Real deployments can use --task-status-provider module:Class to plug in
    robot-side reward/truncation logic. The class may implement reset(),
    evaluate(observation, info), and close().
    """

    def reset(self, *, seed: int | None = None, options: Mapping[str, Any] | None = None) -> None:
        _ = seed, options

    def evaluate(self, observation: Mapping[str, Any], info: Mapping[str, Any]) -> dict[str, Any]:
        _ = observation, info
        return {"reward": 0.0, "truncated": False, "info": {}}

    def close(self) -> None:
        return


class VLACARXSingleArmService:
    _CONFIG_KEYS = frozenset(
        {
            "smoothing_alpha",
            "control_freq",
            "interpolation_steps",
            "chunk_action_mode",
            "rtc_inference_delay",
            "rtc_execute_horizon",
            "video_reward_recording",
            "video_reward_sample_hz",
            "video_reward_output_dir",
            "video_reward_camera",
            "raw_video_recording",
            "raw_video_fps",
            "raw_video_output_dir",
            "raw_video_camera",
            "oopsie_recording",
            "oopsie_output_dir",
            "oopsie_lab_id",
            "oopsie_operator_name",
            "oopsie_policy_name",
            "reset_user_confirmation_required",
            "reset_user_confirmation_timeout_sec",
            "reset_user_confirmation_prompt",
            "operator_episode_control",
        }
    )

    def __init__(
        self,
        *,
        robot_id: str,
        robot: Any,
        observation_adapter: ObservationAdapter,
        action_adapter: ActionAdapter,
        task_status: TaskStatus | Any | None = None,
        instruction: str = DEFAULT_INSTRUCTION,
        rtc_config: RTCConfig | None = None,
        video_reward_config: VideoRewardConfig | None = None,
        raw_video_config: RawVideoConfig | None = None,
        oopsie_config: OopsieRecordingConfig | None = None,
        reset_user_confirmation_config: ResetUserConfirmationConfig | None = None,
        operator_episode_control: bool = False,
    ):
        self.robot_id = robot_id
        self.robot = robot
        self.observation_adapter = observation_adapter
        self.action_adapter = action_adapter
        self.task_status = task_status or TaskStatus()
        self._instruction_lock = threading.Lock()
        self._instruction = str(instruction)
        self._episode_instruction = self._instruction
        self.rtc_config = rtc_config or RTCConfig()
        self._reset_user_confirmation_config = (
            reset_user_confirmation_config or ResetUserConfirmationConfig()
        )
        self.video_recorder = EpisodeVideoRecorder(
            video_reward_config or VideoRewardConfig(),
            robot_id=robot_id,
        )
        initial_raw_video_config = raw_video_config or RawVideoConfig()
        self._validate_raw_video_config(
            initial_raw_video_config,
            control_freq=int(self.robot.runtime_config()["control_freq"]),
        )
        self._raw_video_recorder = EpisodeRawVideoRecorder(
            initial_raw_video_config,
            robot_id=robot_id,
        )
        self.episode_id = 0
        self.episode_len = 0
        self._chunk_index = 0
        self._operator_episode_control = bool(operator_episode_control)
        self._operator_human_success: bool | None = None
        self._operator_end_reason: str | None = None
        self._operator_label_path: str | None = None
        self._pending_episode_finalize: _PendingEpisodeFinalize | None = None
        self._closed = False
        initial_oopsie_config = oopsie_config or OopsieRecordingConfig()
        if self._operator_episode_control and not initial_oopsie_config.enabled:
            raise ValueError(
                "Operator episode control requires Oopsie recording so every "
                "human success/failure label is stored with synchronized "
                "state, action, and video data"
            )
        if (
            initial_oopsie_config.enabled
            and self.action_adapter.config.control_mode != "pose"
        ):
            raise ValueError(
                "Oopsie recording currently requires control_mode='pose' so "
                "executed targets have Cartesian XYZRPY semantics"
            )
        self.synchronized_recorder = SynchronizedEpisodeRecorder(
            robot_id=robot_id,
            raw_video_recorder=self._raw_video_recorder,
            oopsie_config=initial_oopsie_config,
            sample_provider=self._rollout_sample_provider,
        )

    @property
    def raw_video_recorder(self) -> EpisodeRawVideoRecorder:
        return self._raw_video_recorder

    @raw_video_recorder.setter
    def raw_video_recorder(self, recorder: EpisodeRawVideoRecorder) -> None:
        self._raw_video_recorder = recorder
        synchronized = getattr(self, "synchronized_recorder", None)
        if synchronized is not None:
            synchronized.set_raw_video_recorder(recorder)

    def health(self) -> dict[str, Any]:
        return {"status": "ok", "robot_id": self.robot_id}

    @property
    def instruction(self) -> str:
        with self._instruction_lock:
            return self._instruction

    def set_instruction(self, instruction: str) -> str:
        instruction = str(instruction).strip()
        if not instruction:
            raise ValueError("instruction must not be empty")
        with self._instruction_lock:
            self._instruction = instruction
        LOGGER.info("Updated task instruction: %s", instruction)
        return instruction

    def reset(self, *, seed: int | None = None, options: Mapping[str, Any] | None = None) -> dict[str, Any]:
        options = dict(options or {})
        pending_finalize = self._pending_episode_finalize
        if pending_finalize is None:
            # Normal/idempotent fallback. Max-step operator episodes are
            # deliberately kept frozen until after the physical home below.
            if (
                self._operator_episode_control
                and self.synchronized_recorder.oopsie_config.enabled
                and self.synchronized_recorder.active
                and self._operator_human_success is None
            ):
                raise RuntimeError(
                    "Cannot reset an active operator-controlled episode before "
                    "it has an explicit Enter/1/2 human label"
                )
            previous_recording = self.synchronized_recorder.finalize(
                reason="next_reset",
                success=self._operator_human_success,
            )
            if self._operator_human_success is not None:
                self._report_operator_oopsie_publication(
                    previous_recording,
                    episode_id=self.episode_id,
                )
        # Home/reset first. The previous rollout sampler has already frozen at
        # its episode boundary, so this safety motion is never recorded. Keep
        # the completed phase on the pending object so a label/finalize error
        # can be retried without commanding home a second time.
        if pending_finalize is not None:
            self.synchronized_recorder.wait_for_sampler_boundary()
        if pending_finalize is None or not pending_finalize.home_completed:
            self.robot.reset(seed=seed, options=options)
            if pending_finalize is not None:
                pending_finalize.home_completed = True

        previous_episode_finalize = None
        if pending_finalize is not None:
            if pending_finalize.requires_label and pending_finalize.human_success is None:
                self._wait_for_max_step_label(pending_finalize)
                pending_finalize.human_success = self._operator_human_success
                pending_finalize.end_reason = self._operator_end_reason
                pending_finalize.label_path = self._operator_label_path
            else:
                self._operator_human_success = pending_finalize.human_success
                self._operator_end_reason = pending_finalize.end_reason
                self._operator_label_path = pending_finalize.label_path
            previous_episode_finalize = self.synchronized_recorder.finalize(
                reason=pending_finalize.reason,
                success=pending_finalize.human_success,
            )
            self._report_operator_oopsie_publication(
                previous_episode_finalize,
                episode_id=pending_finalize.episode_id,
            )
            previous_episode_finalize.update(
                {
                    "episode_id": int(pending_finalize.episode_id),
                    "human_label": int(bool(pending_finalize.human_success)),
                    "human_success": bool(pending_finalize.human_success),
                    "episode_end_reason": pending_finalize.end_reason,
                    "operator_label_path": pending_finalize.label_path,
                }
            )
            # Clear only after the sinks have actually settled. Exceptions
            # retain the pending phase and human label for a safe retry.
            self._pending_episode_finalize = None

        # A reset may carry the next task instruction. Apply it only after the
        # previous frozen episode has been labelled and published, so its label
        # can never inherit the next episode's instruction.
        if options.get("instruction"):
            self.set_instruction(str(options["instruction"]))

        reset = getattr(self.task_status, "reset", None)
        if callable(reset):
            reset(seed=seed, options=options)
        # This is a separate prompt from the previous episode's 1/2 label. An
        # empty line cannot label an episode, and the label line cannot confirm
        # the restored scene.
        self._wait_for_reset_user_confirmation()
        flush_camera_buffers = getattr(self.robot, "flush_camera_buffers", None)
        if callable(flush_camera_buffers):
            flush_camera_buffers()
        requested_episode_id = self.synchronized_recorder.select_available_episode_id(
            self.episode_id + 1
        )
        self.episode_len = 0
        self._chunk_index = 0
        self._operator_human_success = None
        self._operator_end_reason = None
        self._operator_label_path = None
        try:
            observation = self._observe_normalized()
            episode_instruction = self.instruction
            self.episode_id = self.synchronized_recorder.start(
                episode_id=requested_episode_id,
                instruction=episode_instruction,
                control_freq=int(self.robot.runtime_config()["control_freq"]),
                initial_observation=observation,
            )
            self._episode_instruction = episode_instruction
            self.video_recorder.start(
                episode_id=self.episode_id,
                instruction=episode_instruction,
            )
            self.video_recorder.maybe_sample(observation, force=True)
        except Exception:
            self.synchronized_recorder.finalize(reason="reset_error")
            raise
        return {
            "observation": observation,
            "info": {
                "episode_id": self.episode_id,
                "robot_id": self.robot_id,
                "previous_episode_finalize": previous_episode_finalize,
                "vlm_trace": self.video_recorder.trace(),
            },
        }

    def observe(self) -> dict[str, Any]:
        return {"observation": self._observe_normalized(), "info": {"robot_id": self.robot_id}}

    def finalize_episode(self, *, reason: str = "training_complete") -> dict[str, Any]:
        reason = str(reason).strip()
        if not reason:
            raise ValueError("finalize_episode reason must not be empty")
        if len(reason) > 128:
            raise ValueError("finalize_episode reason must contain at most 128 characters")
        pending_finalize = self._pending_episode_finalize
        if pending_finalize is not None:
            # The first boundary/reason/episode must win. A retry after a
            # max-step label or publication failure resumes the same frozen
            # episode without accepting a second label or homing twice.
            if pending_finalize.reason == "max_episode_steps":
                recording = self._complete_max_step_episode(pending_finalize)
            else:
                recording = self.synchronized_recorder.pending_status()
        elif self._operator_episode_control and self._operator_human_success is None:
            # Freeze every unlabeled operator-controlled boundary. Max-step
            # episodes synchronously collect 1/2 before this RPC returns so
            # VLARLKit can archive the current rollout with its final label.
            pending_finalize = self._freeze_episode_for_operator_label(reason)
            if reason == "max_episode_steps":
                recording = self._complete_max_step_episode(pending_finalize)
            else:
                recording = self.synchronized_recorder.pending_status()
        else:
            recording = self.synchronized_recorder.finalize(
                reason=reason,
                success=self._operator_human_success,
            )
            if self._operator_human_success is not None:
                self._report_operator_oopsie_publication(
                    recording,
                    episode_id=self.episode_id,
                )
            self._pending_episode_finalize = None
        pending_finalize = self._pending_episode_finalize
        response_episode_id = (
            int(pending_finalize.episode_id)
            if pending_finalize is not None
            else int(self.episode_id)
        )
        response_human_success = (
            pending_finalize.human_success
            if pending_finalize is not None
            else self._operator_human_success
        )
        response_end_reason = (
            pending_finalize.end_reason or pending_finalize.reason
            if pending_finalize is not None
            else self._operator_end_reason or reason
        )
        raw_video = recording["raw_video"]
        LOGGER.info(
            "Episode finalize requested: episode_id=%s raw_video_finalized=%s "
            "requested_reason=%s effective_reason=%s",
            response_episode_id,
            raw_video["finalized"],
            reason,
            response_end_reason,
        )
        return {
            "episode_id": response_episode_id,
            "robot_id": self.robot_id,
            "raw_video": raw_video,
            "oopsie": recording.get("oopsie"),
            "recording_dropped_samples": recording.get("dropped_samples", 0),
            "sampling_deadline_miss_count": recording.get(
                "sampling_deadline_miss_count",
                0,
            ),
            "max_sampling_lateness_sec": recording.get(
                "max_sampling_lateness_sec",
                0.0,
            ),
            "human_success": response_human_success,
            "human_label": (
                int(bool(response_human_success))
                if response_human_success is not None
                else None
            ),
            "operator_label_path": self._operator_label_path,
            "status": (
                "pending_reset"
                if self._pending_episode_finalize is not None
                else "finalized"
            ),
            "accepted": True,
            "boundary_frozen": self._pending_episode_finalize is not None,
            "pending_human_label": (
                self._pending_episode_finalize is not None
                and self._pending_episode_finalize.human_success is None
            ),
            "episode_end_reason": response_end_reason,
        }

    def _complete_max_step_episode(
        self,
        pending: _PendingEpisodeFinalize,
    ) -> Mapping[str, Any]:
        """Label, home, and publish a frozen max-step episode exactly once."""
        self.synchronized_recorder.wait_for_sampler_boundary()
        if pending.human_success is None:
            self._wait_for_max_step_label(pending)
            pending.human_success = self._operator_human_success
            pending.end_reason = self._operator_end_reason
            pending.label_path = self._operator_label_path

        # The sampler is already frozen, so this safety motion is excluded
        # from the completed rollout. Persist the label before commanding home.
        if not pending.home_completed:
            self.robot.reset(seed=None, options={})
            pending.home_completed = True

        recording = self.synchronized_recorder.finalize(
            reason=pending.reason,
            success=pending.human_success,
        )
        self._report_operator_oopsie_publication(
            recording,
            episode_id=pending.episode_id,
        )
        return recording

    def _freeze_episode_for_operator_label(
        self,
        reason: str,
    ) -> _PendingEpisodeFinalize:
        """Capture the first boundary and immutable identity of an unlabeled episode."""
        pending = self._pending_episode_finalize
        if pending is not None:
            return pending
        self.synchronized_recorder.request_stop()
        pending = _PendingEpisodeFinalize(
            episode_id=int(self.episode_id),
            reason=str(reason),
            requires_label=True,
            instruction=str(self._episode_instruction),
        )
        self._pending_episode_finalize = pending
        return pending

    def configure(self, **kwargs: Any) -> dict[str, Any]:
        unknown_keys = sorted(set(kwargs) - self._CONFIG_KEYS)
        if unknown_keys:
            raise ValueError(f"Unknown configure keys: {unknown_keys}")
        if (
            self._operator_human_success is not None
            and self.synchronized_recorder.active
        ):
            current_config = self._current_config()
            changed_keys = sorted(
                key for key, value in kwargs.items() if value != current_config[key]
            )
            if changed_keys:
                raise RuntimeError(
                    "Cannot change configuration after the current episode received "
                    "a persisted operator label but before its Oopsie output is "
                    f"finalized; changed keys: {changed_keys}"
                )
            return current_config
        if self._pending_episode_finalize is not None:
            current_config = self._current_config()
            changed_keys = sorted(
                key
                for key, value in kwargs.items()
                if key != "operator_episode_control" and value != current_config[key]
            )
            if changed_keys:
                pending = self._pending_episode_finalize
                raise RuntimeError(
                    "Cannot change robot/recording configuration while pending "
                    f"episode {pending.episode_id} awaits reset/home and a 1/2 label; "
                    f"changed keys: {changed_keys}"
                )
            # Permit exact replay after a transport reconnect. Toggling the
            # operator feature only affects future episodes; the pending
            # object's requires_label flag is immutable for this episode.
            if "operator_episode_control" in kwargs:
                self._operator_episode_control = bool(
                    kwargs["operator_episode_control"]
                )
                current_config["operator_episode_control"] = (
                    self._operator_episode_control
                )
            return current_config

        robot_updates: dict[str, Any] = {}
        rtc_updates: dict[str, Any] = {}
        video_config_updates: dict[str, Any] = {}
        raw_video_config_updates: dict[str, Any] = {}
        oopsie_config_updates: dict[str, Any] = {}
        reset_confirmation_updates: dict[str, Any] = {}
        operator_episode_control = self._operator_episode_control

        if "smoothing_alpha" in kwargs:
            smoothing_alpha = float(kwargs["smoothing_alpha"])
            if not 0.0 < smoothing_alpha <= 1.0:
                raise ValueError(f"smoothing_alpha must be in (0, 1], got {smoothing_alpha}")
            robot_updates["smoothing_alpha"] = smoothing_alpha
        if "control_freq" in kwargs:
            control_freq = int(kwargs["control_freq"])
            if control_freq < 1:
                raise ValueError(f"control_freq must be >= 1, got {control_freq}")
            robot_updates["control_freq"] = control_freq
        if "interpolation_steps" in kwargs:
            interpolation_steps = int(kwargs["interpolation_steps"])
            if interpolation_steps < 1:
                raise ValueError(f"interpolation_steps must be >= 1, got {interpolation_steps}")
            robot_updates["interpolation_steps"] = interpolation_steps
        if "chunk_action_mode" in kwargs:
            robot_updates["chunk_action_mode"] = validate_chunk_action_mode(kwargs["chunk_action_mode"])

        if "rtc_inference_delay" in kwargs:
            rtc_inference_delay = int(kwargs["rtc_inference_delay"])
            if rtc_inference_delay < 0:
                raise ValueError(f"rtc_inference_delay must be >= 0, got {rtc_inference_delay}")
            rtc_updates["inference_delay"] = rtc_inference_delay
        if "rtc_execute_horizon" in kwargs:
            rtc_execute_horizon = int(kwargs["rtc_execute_horizon"])
            if rtc_execute_horizon < 1:
                raise ValueError(f"rtc_execute_horizon must be >= 1, got {rtc_execute_horizon}")
            rtc_updates["execute_horizon"] = rtc_execute_horizon

        if "video_reward_recording" in kwargs:
            video_config_updates["enabled"] = bool(kwargs["video_reward_recording"])
        if "video_reward_sample_hz" in kwargs:
            sample_hz = float(kwargs["video_reward_sample_hz"])
            if sample_hz <= 0.0:
                raise ValueError(f"video_reward_sample_hz must be > 0, got {sample_hz}")
            video_config_updates["sample_hz"] = sample_hz
        if "video_reward_output_dir" in kwargs:
            output_dir = str(kwargs["video_reward_output_dir"])
            if not output_dir:
                raise ValueError("video_reward_output_dir must not be empty")
            video_config_updates["output_dir"] = output_dir
        if "video_reward_camera" in kwargs:
            camera = str(kwargs["video_reward_camera"])
            if camera not in ("main_image", "wrist_image"):
                raise ValueError("video_reward_camera must be 'main_image' or 'wrist_image'")
            video_config_updates["camera"] = camera

        if "raw_video_recording" in kwargs:
            raw_video_config_updates["enabled"] = bool(kwargs["raw_video_recording"])
        if "raw_video_fps" in kwargs:
            raw_video_config_updates["fps"] = float(kwargs["raw_video_fps"])
        if "raw_video_output_dir" in kwargs:
            raw_video_config_updates["output_dir"] = str(kwargs["raw_video_output_dir"])
        if "raw_video_camera" in kwargs:
            raw_video_config_updates["camera"] = str(kwargs["raw_video_camera"])

        if "oopsie_recording" in kwargs:
            oopsie_config_updates["enabled"] = bool(kwargs["oopsie_recording"])
        if "oopsie_output_dir" in kwargs:
            oopsie_config_updates["output_dir"] = str(kwargs["oopsie_output_dir"])
        if "oopsie_lab_id" in kwargs:
            oopsie_config_updates["lab_id"] = str(kwargs["oopsie_lab_id"])
        if "oopsie_operator_name" in kwargs:
            oopsie_config_updates["operator_name"] = str(kwargs["oopsie_operator_name"])
        if "oopsie_policy_name" in kwargs:
            oopsie_config_updates["policy_name"] = str(kwargs["oopsie_policy_name"])

        if "reset_user_confirmation_required" in kwargs:
            reset_confirmation_updates["required"] = bool(kwargs["reset_user_confirmation_required"])
        if "reset_user_confirmation_timeout_sec" in kwargs:
            timeout_sec = float(kwargs["reset_user_confirmation_timeout_sec"])
            if not np.isfinite(timeout_sec) or timeout_sec < 0.0:
                raise ValueError(
                    "reset_user_confirmation_timeout_sec must be finite and >= 0, "
                    f"got {timeout_sec}"
                )
            reset_confirmation_updates["timeout_sec"] = timeout_sec
        if "reset_user_confirmation_prompt" in kwargs:
            prompt = kwargs["reset_user_confirmation_prompt"]
            reset_confirmation_updates["prompt"] = None if prompt is None else str(prompt)
        if "operator_episode_control" in kwargs:
            operator_episode_control = bool(kwargs["operator_episode_control"])

        next_rtc_config = replace(self.rtc_config, **rtc_updates)
        if next_rtc_config.execute_horizon < next_rtc_config.inference_delay:
            raise ValueError(
                "rtc_execute_horizon must be >= rtc_inference_delay, got "
                f"{next_rtc_config.execute_horizon} < {next_rtc_config.inference_delay}"
            )
        next_video_config = replace(
            self.video_recorder.config,
            **video_config_updates,
        )
        next_raw_video_config = replace(
            self.raw_video_recorder.config,
            **raw_video_config_updates,
        )
        next_reset_confirmation_config = replace(
            self._reset_user_confirmation_config,
            **reset_confirmation_updates,
        )
        next_oopsie_config = replace(
            self.synchronized_recorder.oopsie_config,
            **oopsie_config_updates,
        )
        if operator_episode_control and not next_oopsie_config.enabled:
            raise ValueError(
                "Operator episode control requires Oopsie recording so every "
                "human success/failure label is persisted"
            )
        if (
            next_oopsie_config.enabled
            and self.action_adapter.config.control_mode != "pose"
        ):
            raise ValueError(
                "Oopsie recording currently requires control_mode='pose'"
            )
        current_runtime_config = self.robot.runtime_config()
        next_control_freq = int(
            robot_updates.get("control_freq", current_runtime_config["control_freq"])
        )
        self._validate_raw_video_config(
            next_raw_video_config,
            control_freq=next_control_freq,
        )
        configure_runtime = getattr(self.robot, "configure_runtime", None)
        if robot_updates and not callable(configure_runtime):
            raise ValueError("Robot controller does not support runtime configuration")

        raw_config_changed = next_raw_video_config != self.raw_video_recorder.config
        control_freq_changed = (
            next_control_freq != int(current_runtime_config["control_freq"])
        )
        if robot_updates:
            configure_runtime(**robot_updates)
        if raw_config_changed:
            if self.synchronized_recorder.active:
                self.synchronized_recorder.finalize(reason="raw_video_reconfigured")
            self.raw_video_recorder.configure(next_raw_video_config)
        elif control_freq_changed and self.synchronized_recorder.active:
            self.synchronized_recorder.finalize(reason="control_freq_changed")
        if next_oopsie_config != self.synchronized_recorder.oopsie_config:
            self.synchronized_recorder.configure_oopsie(next_oopsie_config)
        self.rtc_config = next_rtc_config
        if next_video_config != self.video_recorder.config:
            self.video_recorder.configure(next_video_config)
        self._reset_user_confirmation_config = next_reset_confirmation_config
        self._operator_episode_control = operator_episode_control

        return self._current_config()

    def _ensure_cameras_ready_for_action(self) -> None:
        ensure_ready = getattr(self.robot, "ensure_cameras_ready_for_action", None)
        if callable(ensure_ready):
            ensure_ready()

    def _ensure_no_pending_episode_action(self, method: str) -> None:
        pending = self._pending_episode_finalize
        if pending is None:
            return
        raise RuntimeError(
            f"Cannot execute {method} while pending episode {pending.episode_id} awaits "
            "reset/home and a mandatory 1/2 label"
        )

    def _camera_reconnect_state(self) -> dict[str, int]:
        get_state = getattr(self.robot, "camera_reconnect_state", None)
        if not callable(get_state):
            return {}
        state = get_state()
        if not isinstance(state, Mapping):
            return {}
        return {str(name): int(generation) for name, generation in state.items()}

    def _camera_sequence_state(self) -> dict[str, int]:
        get_state = getattr(self.robot, "camera_sequence_state", None)
        if not callable(get_state):
            return {}
        state = get_state()
        if not isinstance(state, Mapping):
            return {}
        return {str(name): int(sequence) for name, sequence in state.items()}

    def _reconnected_cameras_since(
        self,
        previous_state: Mapping[str, int],
    ) -> tuple[dict[str, int], list[str]]:
        current_state = self._camera_reconnect_state()
        reconnected = sorted(
            camera_name
            for camera_name, generation in current_state.items()
            if generation > int(previous_state.get(camera_name, 0))
        )
        return current_state, reconnected

    def step(self, *, action: Any) -> dict[str, Any]:
        self._ensure_no_pending_episode_action("step")
        action_arr = np.asarray(action, dtype=np.float32).reshape(-1)
        LOGGER.info("Received action shape=%s values=%s", action_arr.shape, action_arr.tolist())
        action_7d = self.action_adapter.normalize(action)
        self._ensure_cameras_ready_for_action()
        camera_reconnect_state = self._camera_reconnect_state()
        chunk_t_start = self.video_recorder.episode_time()
        controller_info = self.robot.execute_action(
            action_7d,
            control_mode=self.action_adapter.config.control_mode,
        )
        result = self._finish_executed_action(
            raw_action=action_arr,
            action_7d=action_7d,
            controller_info=controller_info,
        )
        _, reconnected_cameras = self._reconnected_cameras_since(
            camera_reconnect_state
        )
        if reconnected_cameras:
            result["info"]["camera_reconnected"] = True
            result["info"]["reconnected_cameras"] = reconnected_cameras
            if self._operator_episode_control and self._operator_human_success is None:
                self._freeze_episode_for_operator_label("camera_reconnected")
                result["info"]["pending_human_label"] = True
            else:
                self.synchronized_recorder.request_stop()
        chunk_t_end = self.video_recorder.episode_time()
        chunk = {
            "chunk_index": self._chunk_index,
            "timestamp_start_sec": round(chunk_t_start, 6),
            "timestamp_end_sec": round(chunk_t_end, 6),
            "chunk_size": 1,
            "executed_count": 1,
        }
        self.video_recorder.record_chunk(**chunk)
        self._chunk_index += 1
        result["info"]["vlm_trace"] = self.video_recorder.trace(
            chunk=chunk,
            include_frames=True,
        )
        return result

    def chunk_step(self, *, action_chunk: Any) -> dict[str, Any]:
        self._ensure_no_pending_episode_action("chunk_step")
        action_chunk_arr = np.asarray(action_chunk, dtype=np.float32)
        if action_chunk_arr.ndim != 2:
            raise ValueError(f"chunk_step action_chunk must have shape [chunk, action_dim], got {action_chunk_arr.shape}")
        if action_chunk_arr.shape[0] < 1:
            raise ValueError("chunk_step action_chunk must contain at least one action")

        LOGGER.info("Received action_chunk shape=%s", action_chunk_arr.shape)
        action_chunk_7d = [self.action_adapter.normalize(action) for action in action_chunk_arr]
        self._ensure_cameras_ready_for_action()
        camera_reconnect_state = self._camera_reconnect_state()
        rewards = np.zeros(action_chunk_arr.shape[0], dtype=np.float32)
        terminations = np.zeros(action_chunk_arr.shape[0], dtype=bool)
        truncations = np.zeros(action_chunk_arr.shape[0], dtype=bool)
        step_infos: list[dict[str, Any] | None] = [None] * action_chunk_arr.shape[0]
        final_observation: dict[str, Any] | None = None
        chunk_index = self._chunk_index
        chunk_t_start = self.video_recorder.episode_time()

        def after_action(chunk_index: int, controller_info: Mapping[str, Any]) -> bool:
            nonlocal camera_reconnect_state, final_observation
            result = self._finish_executed_action(
                raw_action=action_chunk_arr[chunk_index],
                action_7d=action_chunk_7d[chunk_index],
                controller_info=controller_info,
            )
            camera_reconnect_state, reconnected_cameras = (
                self._reconnected_cameras_since(camera_reconnect_state)
            )
            if reconnected_cameras:
                result["info"]["camera_reconnected"] = True
                result["info"]["reconnected_cameras"] = reconnected_cameras
                if self._operator_episode_control and self._operator_human_success is None:
                    self._freeze_episode_for_operator_label("camera_reconnected")
                    result["info"]["pending_human_label"] = True
                else:
                    self.synchronized_recorder.request_stop()
            final_observation = result["observation"]
            rewards[chunk_index] = float(result["reward"])
            truncations[chunk_index] = bool(result["truncated"])
            if self._poll_for_early_success():
                terminations[chunk_index] = True
                result["info"]["human_success"] = True
                result["info"]["episode_end_reason"] = "operator_success_enter"
                self.synchronized_recorder.request_stop()
            step_infos[chunk_index] = dict(result["info"])
            return bool(terminations[chunk_index] or result["truncated"] or reconnected_cameras)

        execute_action_chunk = getattr(self.robot, "execute_action_chunk", None)
        if not callable(execute_action_chunk):
            raise ValueError("Robot controller does not support chunk_step")
        controller_result = execute_action_chunk(
            action_chunk_7d,
            control_mode=self.action_adapter.config.control_mode,
            after_action=after_action,
        )

        executed_count = int(controller_result.get("executed_count", 0)) if isinstance(controller_result, Mapping) else 0
        if executed_count <= 0:
            raise RuntimeError("chunk_step executed zero actions")
        if executed_count < action_chunk_arr.shape[0]:
            truncations[executed_count:] = True
        if final_observation is None:
            final_observation = self._observe_normalized()
            self.video_recorder.maybe_sample(final_observation)

        chunk_t_end = self.video_recorder.episode_time()
        chunk_trace = {
            "chunk_index": chunk_index,
            "timestamp_start_sec": round(chunk_t_start, 6),
            "timestamp_end_sec": round(chunk_t_end, 6),
            "chunk_size": int(action_chunk_arr.shape[0]),
            "executed_count": executed_count,
        }
        self.video_recorder.record_chunk(**chunk_trace)
        self._chunk_index += 1

        chunk_info = {
            "episode_len": self.episode_len,
            "robot_id": self.robot_id,
            "chunk_size": int(action_chunk_arr.shape[0]),
            "executed_count": executed_count,
            "step_infos": step_infos,
            "rtc": self._rtc_info(),
            "human_success": self._operator_human_success,
            "episode_end_reason": self._operator_end_reason,
            "vlm_trace": self.video_recorder.trace(
                chunk=chunk_trace,
                include_frames=True,
            ),
        }
        return {
            "observation": final_observation,
            "rewards": rewards.astype(np.float32).tolist(),
            "terminations": terminations.astype(bool).tolist(),
            "truncations": truncations.astype(bool).tolist(),
            "infos": step_infos,
            "executed_count": executed_count,
            "info": chunk_info,
        }

    def handle_request(self, request: Mapping[str, Any]) -> dict[str, Any]:
        method = request.get("method")
        kwargs = request.get("kwargs", {})
        if not isinstance(kwargs, Mapping):
            raise ValueError("request['kwargs'] must be a mapping")

        if method == "health":
            return self.health()
        if method == "reset":
            return self.reset(seed=kwargs.get("seed"), options=kwargs.get("options", {}))
        if method == "observe":
            return self.observe()
        if method == "finalize_episode":
            return self.finalize_episode(
                reason=kwargs.get("reason", "training_complete")
            )
        if method == "configure":
            return self.configure(**dict(kwargs))
        if method == "step":
            if "action" not in kwargs:
                raise ValueError("step requires kwargs['action']")
            return self.step(action=kwargs["action"])
        if method == "chunk_step":
            if "action_chunk" not in kwargs:
                raise ValueError("chunk_step requires kwargs['action_chunk']")
            return self.chunk_step(action_chunk=kwargs["action_chunk"])
        raise ValueError(f"Unknown method: {method}")

    def close(self, *, reset_robot: bool = False) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            pending_finalize = self._pending_episode_finalize
            if (
                pending_finalize is None
                and reset_robot
                and self._operator_episode_control
                and self.synchronized_recorder.oopsie_config.enabled
                and self.synchronized_recorder.active
                and self.episode_len > 0
                and self._operator_human_success is None
            ):
                pending_finalize = self._freeze_episode_for_operator_label(
                    "service_close"
                )
            if pending_finalize is None:
                # A normal active episode is sealed before shutdown home motion;
                # home is a safety action, not part of the rollout timeline.
                try:
                    recording = self.synchronized_recorder.finalize(
                        reason="service_close",
                        success=self._operator_human_success,
                    )
                    if self._operator_human_success is not None:
                        self._report_operator_oopsie_publication(
                            recording,
                            episode_id=self.episode_id,
                        )
                except Exception:  # noqa: BLE001 - resources must still close.
                    LOGGER.exception(
                        "Failed to finalize synchronized rollout during service shutdown; "
                        "operator_label_path=%s",
                        self._operator_label_path,
                    )

                try:
                    if reset_robot:
                        LOGGER.info("Resetting robot before shutdown")
                        self.robot.reset(seed=None, options={"reason": "shutdown"})
                except Exception:  # noqa: BLE001 - shutdown must still release resources.
                    LOGGER.exception("Robot shutdown command failed; continuing close")
            else:
                # A max-step episode has already frozen its recording boundary.
                # On the production graceful-close path, preserve the operator
                # contract: home first, require 1/2, then publish the previous
                # episode. A non-hardware close cannot safely command home or
                # prompt, so it seals raw output and lets the unlabeled Oopsie
                # exporter abort explicitly instead of guessing a label.
                home_ready_for_label = bool(pending_finalize.home_completed)
                if reset_robot and not home_ready_for_label:
                    try:
                        self.synchronized_recorder.wait_for_sampler_boundary()
                        LOGGER.info(
                            "Resetting robot before labeling pending episode %s",
                            pending_finalize.episode_id,
                        )
                        self.robot.reset(seed=None, options={"reason": "shutdown"})
                        pending_finalize.home_completed = True
                        home_ready_for_label = True
                    except Exception:  # noqa: BLE001 - still close resources.
                        LOGGER.exception(
                            "Robot shutdown reset failed before pending episode label; "
                            "the Oopsie episode will remain unlabeled"
                        )
                if (
                    reset_robot
                    and home_ready_for_label
                    and pending_finalize.requires_label
                    and pending_finalize.human_success is None
                ):
                    try:
                        self._wait_for_max_step_label(pending_finalize)
                        pending_finalize.human_success = self._operator_human_success
                        pending_finalize.end_reason = self._operator_end_reason
                        pending_finalize.label_path = self._operator_label_path
                    except (Exception, KeyboardInterrupt):
                        LOGGER.exception(
                            "Pending episode label was not completed during shutdown; "
                            "the Oopsie episode will be discarded rather than guessed"
                        )
                try:
                    recording = self.synchronized_recorder.finalize(
                        reason=pending_finalize.reason,
                        success=pending_finalize.human_success,
                    )
                    if pending_finalize.human_success is not None:
                        self._report_operator_oopsie_publication(
                            recording,
                            episode_id=pending_finalize.episode_id,
                        )
                        self._pending_episode_finalize = None
                    else:
                        LOGGER.error(
                            "Pending episode %s closed without a human label; no "
                            "valid Oopsie HDF5 was published",
                            pending_finalize.episode_id,
                        )
                except Exception:  # noqa: BLE001 - resources must still close.
                    LOGGER.exception(
                        "Failed to finalize pending synchronized rollout during shutdown; "
                        "episode_id=%s operator_label_path=%s",
                        pending_finalize.episode_id,
                        pending_finalize.label_path,
                    )
        finally:
            self.video_recorder.finalize()
            for target in (self.task_status, self.robot):
                close = getattr(target, "close", None)
                if callable(close):
                    close()

    def _observe_normalized(self) -> dict[str, Any]:
        raw_obs = self.robot.get_observation()
        observation = self.observation_adapter.normalize(
            raw_obs,
            fallback_instruction=self.instruction,
        )
        # The service owns the live task instruction. Robot backends may expose
        # a stale startup value, especially after an HTTP update.
        observation["instruction"] = self.instruction
        return observation

    def _rollout_sample_provider(
        self,
        observation: Mapping[str, Any] | None,
        *,
        after_camera_sequences: Mapping[str, int] | None = None,
    ) -> dict[str, Any]:
        if observation is None:
            get_snapshot = getattr(self.robot, "get_rollout_snapshot", None)
            if callable(get_snapshot):
                snapshot = get_snapshot(
                    after_camera_sequences=after_camera_sequences,
                )
                raw_observation = snapshot.get("observation")
                if not isinstance(raw_observation, Mapping):
                    raise ValueError("robot rollout snapshot is missing observation")
                normalized = self.observation_adapter.normalize(
                    raw_observation,
                    fallback_instruction=self.instruction,
                )
                cartesian_state = snapshot.get(
                    "cartesian_state",
                    normalized["state"],
                )
                joint_position = snapshot.get("joint_position")
                camera_sequences = snapshot.get("camera_sequences", {})
            else:
                normalized = self._observe_normalized()
                cartesian_state = normalized["state"]
                joint_position = None
                camera_sequences = {}
        else:
            normalized = dict(observation)
            cartesian_state = normalized["state"]
            joint_position = None
            camera_sequences = {}

        if joint_position is None:
            get_joints = getattr(self.robot, "get_joint_positions", None)
            if callable(get_joints):
                joint_position = get_joints()
            else:
                joint_position = np.asarray(cartesian_state)[:6]
        normalized["instruction"] = self.instruction
        return {
            "observation": normalized,
            "cartesian_state": cartesian_state,
            "joint_position": joint_position,
            "camera_sequences": camera_sequences,
        }

    def _evaluate_task(self, observation: Mapping[str, Any], info: Mapping[str, Any]) -> dict[str, Any]:
        evaluate = getattr(self.task_status, "evaluate", None)
        if not callable(evaluate):
            return {"reward": 0.0, "truncated": False, "info": {}}
        status = evaluate(observation, info)
        if status is None:
            return {"reward": 0.0, "truncated": False, "info": {}}
        if not isinstance(status, Mapping):
            raise ValueError(f"Task status provider returned {type(status).__name__}, expected mapping")
        return dict(status)

    def _finish_executed_action(
        self,
        *,
        raw_action: np.ndarray,
        action_7d: Sequence[float],
        controller_info: Mapping[str, Any] | None,
    ) -> dict[str, Any]:
        execution_info = {
            "raw_action": np.asarray(raw_action, dtype=np.float32).reshape(-1).tolist(),
            "action_7d": list(action_7d),
            "control_mode": self.action_adapter.config.control_mode,
        }
        if isinstance(controller_info, Mapping):
            execution_info.update(dict(controller_info))
        executed_absolute_target = execution_info.get("target_after_smoothing")
        recording_error: str | None = None
        if executed_absolute_target is not None or (
            self.action_adapter.config.control_mode == "absolute_joint"
        ):
            try:
                self.synchronized_recorder.note_action(
                    executed_absolute_target=(
                        action_7d
                        if executed_absolute_target is None
                        else executed_absolute_target
                    ),
                )
            except Exception as exc:  # noqa: BLE001 - action already ran.
                LOGGER.exception("Failed to publish executed rollout action")
                recording_error = str(exc)
                execution_info["recording_error"] = recording_error

        # RPC observations use the latest camera-worker cache. The independent
        # recorder sampler owns fixed-rate state/video snapshots; never wait
        # for a new camera frame or encoder I/O on the command path.
        observation = self._observe_normalized()
        if executed_absolute_target is None and (
            self.action_adapter.config.control_mode != "absolute_joint"
        ):
            # Compatibility fallback for custom controllers that do not report
            # their actual absolute target. Production ARX controllers always
            # report target_after_smoothing, so their completion event is
            # published before this observation is acquired.
            executed_absolute_target = observation["state"]
            try:
                self.synchronized_recorder.note_action(
                    executed_absolute_target=executed_absolute_target,
                )
            except Exception as exc:  # noqa: BLE001 - action already ran.
                LOGGER.exception("Failed to publish fallback rollout action")
                recording_error = str(exc)
                execution_info["recording_error"] = recording_error
        self.episode_len += 1
        self.video_recorder.maybe_sample(observation)
        base_info = {
            "episode_len": self.episode_len,
            "robot_id": self.robot_id,
            "executed_action": list(action_7d),
            "execution": execution_info,
            "rtc": self._rtc_info(),
        }
        status = self._evaluate_task(observation, base_info)
        info = dict(base_info)
        info.update(status.get("info", {}))
        if recording_error is not None:
            info["raw_video_error"] = recording_error
        result = {
            "observation": observation,
            "reward": float(status.get("reward", 0.0)),
            "truncated": bool(status.get("truncated", False)),
            "info": info,
        }
        if result["truncated"]:
            if self._operator_episode_control and self._operator_human_success is None:
                self._freeze_episode_for_operator_label("robot_truncated")
                result["info"]["pending_human_label"] = True
            else:
                self.synchronized_recorder.request_stop()
                if not self._operator_episode_control:
                    self.synchronized_recorder.finalize(reason="robot_truncated")
        return result

    def _current_config(self) -> dict[str, Any]:
        runtime_config = self.robot.runtime_config()
        return {
            "smoothing_alpha": float(runtime_config["smoothing_alpha"]),
            "control_freq": int(runtime_config["control_freq"]),
            "interpolation_steps": int(runtime_config["interpolation_steps"]),
            "chunk_action_mode": str(runtime_config["chunk_action_mode"]),
            "rtc_inference_delay": int(self.rtc_config.inference_delay),
            "rtc_execute_horizon": int(self.rtc_config.execute_horizon),
            "video_reward_recording": bool(self.video_recorder.config.enabled),
            "video_reward_sample_hz": float(self.video_recorder.config.sample_hz),
            "video_reward_output_dir": self.video_recorder.config.output_dir,
            "video_reward_camera": self.video_recorder.config.camera,
            "raw_video_recording": bool(self.raw_video_recorder.config.enabled),
            "raw_video_fps": float(self.raw_video_recorder.config.fps),
            "raw_video_output_dir": self.raw_video_recorder.config.output_dir,
            "raw_video_camera": self.raw_video_recorder.config.camera,
            "oopsie_recording": bool(self.synchronized_recorder.oopsie_config.enabled),
            "oopsie_output_dir": self.synchronized_recorder.oopsie_config.output_dir,
            "oopsie_lab_id": self.synchronized_recorder.oopsie_config.lab_id,
            "oopsie_operator_name": self.synchronized_recorder.oopsie_config.operator_name,
            "oopsie_policy_name": self.synchronized_recorder.oopsie_config.policy_name,
            "reset_user_confirmation_required": bool(self._reset_user_confirmation_config.required),
            "reset_user_confirmation_timeout_sec": float(self._reset_user_confirmation_config.timeout_sec),
            "reset_user_confirmation_prompt": self._reset_user_confirmation_config.prompt,
            "operator_episode_control": self._operator_episode_control,
        }

    @staticmethod
    def _validate_raw_video_config(
        config: RawVideoConfig,
        *,
        control_freq: int,
    ) -> None:
        if config.enabled and not np.isclose(config.fps, float(control_freq)):
            raise ValueError(
                "raw_video_fps must equal control_freq when raw video recording "
                f"is enabled, got {config.fps} != {control_freq}"
            )

    def _poll_for_early_success(self) -> bool:
        if not self._operator_episode_control or not sys.stdin.isatty():
            return False
        fd = _stdin_fileno()
        if fd is None:
            return False
        ready, _, _ = select.select([fd], [], [], 0.0)
        if not ready:
            return False
        line = os.read(fd, 4096).decode(sys.stdin.encoding or "utf-8", errors="replace")
        if line.strip():
            LOGGER.warning("Ignoring episode-control input during rollout: %r", line.strip())
            return False
        oopsie = self.synchronized_recorder.pending_status().get("oopsie")
        if isinstance(oopsie, Mapping):
            sample_count = int(oopsie.get("sample_count", 0) or 0)
            minimum_samples = int(self.robot.runtime_config()["control_freq"])
            if sample_count < minimum_samples:
                LOGGER.warning(
                    "Ignoring early-success Enter before the Oopsie minimum "
                    "duration (%d/%d synchronized samples)",
                    sample_count,
                    minimum_samples,
                )
                return False
        self._set_operator_label(
            success=True,
            end_reason="operator_success_enter",
            label_value="enter",
            finalize_reason="operator_success",
            episode_id=self.episode_id,
            instruction=self._episode_instruction,
        )
        LOGGER.info("Operator marked episode %s successful; ending after this action", self.episode_id)
        return True

    def _set_operator_label(
        self,
        *,
        success: bool,
        end_reason: str,
        label_value: str,
        finalize_reason: str,
        episode_id: int | None = None,
        instruction: str | None = None,
    ) -> str:
        """Atomically persist one human label before accepting it in memory."""
        config = self.synchronized_recorder.oopsie_config
        if not config.enabled:
            raise RuntimeError(
                "Cannot accept an operator label because Oopsie recording is disabled"
            )
        resolved_episode_id = int(self.episode_id if episode_id is None else episode_id)
        resolved_instruction = str(
            self._episode_instruction if instruction is None else instruction
        )
        label = OperatorLabelStore(
            robot_id=self.robot_id,
            oopsie_output_dir=config.output_dir,
        ).persist(
            episode_id=resolved_episode_id,
            instruction=resolved_instruction,
            success=success,
            end_reason=end_reason,
            label_value=label_value,
            finalize_reason=finalize_reason,
        )

        self._operator_human_success = label.success
        self._operator_end_reason = label.end_reason
        self._operator_label_path = label.path
        pending = self._pending_episode_finalize
        if pending is not None and pending.episode_id == resolved_episode_id:
            pending.human_success = label.success
            pending.end_reason = label.end_reason
            pending.label_path = label.path
        return self._operator_label_path

    def _report_operator_oopsie_publication(
        self,
        recording: Mapping[str, Any],
        *,
        episode_id: int,
    ) -> bool:
        """Report whether a labeled episode produced publishable Oopsie output."""
        if not self.synchronized_recorder.oopsie_config.enabled:
            return True
        oopsie = recording.get("oopsie")
        dropped_samples = int(recording.get("dropped_samples", 0) or 0)
        if (
            isinstance(oopsie, Mapping)
            and oopsie.get("complete") is True
            and dropped_samples == 0
        ):
            return True
        error = None
        if isinstance(oopsie, Mapping):
            error = oopsie.get("error")
        error = error or recording.get("oopsie_error")
        if not error and dropped_samples:
            error = f"{dropped_samples} synchronized sample(s) dropped"
        error = error or "unknown Oopsie finalization error"
        LOGGER.error(
            "Operator label was persisted, but the synchronized Oopsie episode "
            "%s was not published: %s; dropped_samples=%s. The episode is "
            "excluded from Oopsie data and training will continue; "
            "operator_label_path=%s",
            int(episode_id),
            error,
            dropped_samples,
            self._operator_label_path,
        )
        return False

    def _wait_for_max_step_label(
        self,
        pending: _PendingEpisodeFinalize | None = None,
    ) -> None:
        if self._operator_human_success is not None:
            return
        if not sys.stdin.isatty():
            raise RuntimeError("operator_episode_control=true needs interactive stdin on the robot service process")
        # Accept only input entered after this prompt became visible. Blank
        # Enter and all non-ASCII/extra text are invalid.
        _discard_pending_stdin_input()
        boundary_message = (
            "Reached max episode steps"
            if pending is not None and pending.reason == "max_episode_steps"
            else "Episode stopped"
        )
        print(
            f"[{self.robot_id}] {boundary_message}. Label it "
            "with 1=success or 2=failure: ",
            end="",
            file=sys.stderr,
            flush=True,
        )
        while True:
            line = _read_stdin_line_with_timeout(0.0)
            if line is None or line == "":
                raise RuntimeError("stdin closed while waiting for the episode label")
            label = line.strip()
            if label == "1":
                self._set_operator_label(
                    success=True,
                    end_reason="operator_success_label",
                    label_value="1",
                    finalize_reason=(pending.reason if pending is not None else "max_episode_steps"),
                    episode_id=(pending.episode_id if pending is not None else self.episode_id),
                    instruction=(pending.instruction if pending is not None else self._episode_instruction),
                )
                break
            if label == "2":
                self._set_operator_label(
                    success=False,
                    end_reason="operator_failure_label",
                    label_value="2",
                    finalize_reason=(pending.reason if pending is not None else "max_episode_steps"),
                    episode_id=(pending.episode_id if pending is not None else self.episode_id),
                    instruction=(pending.instruction if pending is not None else self._episode_instruction),
                )
                break
            print("Please enter 1 (success) or 2 (failure): ", end="", file=sys.stderr, flush=True)
        print(file=sys.stderr, flush=True)
        labeled_episode_id = pending.episode_id if pending is not None else self.episode_id
        LOGGER.info(
            "Operator labeled episode %s: success=%s",
            labeled_episode_id,
            self._operator_human_success,
        )

    def _wait_for_reset_user_confirmation(self) -> None:
        config = self._reset_user_confirmation_config
        if not config.required:
            return
        if not sys.stdin.isatty():
            raise RuntimeError(
                "reset_user_confirmation_required=true needs an interactive "
                "stdin on the robot service process."
            )

        prompt = config.prompt
        if prompt is None:
            wait_description = (
                "no timeout" if config.timeout_sec == 0.0
                else f"timeout {config.timeout_sec:.0f}s"
            )
            prompt = (
                f"[{self.robot_id}] Reset/home complete. Restore the scene, "
                f"then press Enter to start the next episode "
                f"({wait_description}): "
            )
        if config.timeout_sec == 0.0:
            LOGGER.info("Waiting indefinitely for operator reset confirmation")
        else:
            LOGGER.info(
                "Waiting for operator reset confirmation (timeout %.1fs)",
                config.timeout_sec,
            )
        # A confirmation must come after this prompt. Discard Enter presses left
        # over from the previous reset before accepting a new episode.
        _discard_pending_stdin_input()
        print(prompt, end="", file=sys.stderr, flush=True)
        try:
            line = _read_stdin_line_with_timeout(config.timeout_sec)
        finally:
            _discard_pending_stdin_input()
        print(file=sys.stderr, flush=True)
        if line is None:
            if config.timeout_sec == 0.0:
                raise RuntimeError(
                    "Infinite reset confirmation wait returned without stdin input."
                )
            message = (
                "Operator reset confirmation timed out after "
                f"{config.timeout_sec:.1f}s; refusing to start the episode."
            )
            LOGGER.error(message)
            raise TimeoutError(message)
        if line == "":
            raise RuntimeError("stdin closed while waiting for operator reset confirmation.")
        LOGGER.info("Operator reset confirmation received.")

    def _rtc_info(self) -> dict[str, Any]:
        suffix_len = max(0, int(self.rtc_config.execute_horizon) - int(self.rtc_config.inference_delay))
        return {
            "enabled": False,
            "mode": "executor_metadata",
            "inference_delay": int(self.rtc_config.inference_delay),
            "execute_horizon": int(self.rtc_config.execute_horizon),
            "prefix_len": int(self.rtc_config.inference_delay),
            "suffix_len": suffix_len,
            "cycle_index": self.episode_len,
        }


def _instruction_http_handler(
    service: VLACARXSingleArmService,
) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        def _send_json(self, status: int, payload: Mapping[str, Any]) -> None:
            body = json.dumps(dict(payload), ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(body)

        def _path(self) -> str:
            return self.path.split("?", 1)[0].rstrip("/") or "/"

        def do_GET(self) -> None:  # noqa: N802 - BaseHTTPRequestHandler API.
            if self._path() == "/instruction":
                self._send_json(200, {"instruction": service.instruction})
                return
            if self._path() == "/health":
                self._send_json(200, service.health())
                return
            self._send_json(404, {"error": "not found"})

        def do_PUT(self) -> None:  # noqa: N802 - BaseHTTPRequestHandler API.
            if self._path() != "/instruction":
                self._send_json(404, {"error": "not found"})
                return
            try:
                content_length = int(self.headers.get("Content-Length", "0"))
                if content_length <= 0 or content_length > 64 * 1024:
                    raise ValueError("instruction body must contain 1 to 65536 bytes")
                body = self.rfile.read(content_length).decode("utf-8")
                content_type = self.headers.get("Content-Type", "").split(";", 1)[0]
                if content_type == "application/json":
                    payload = json.loads(body)
                    if not isinstance(payload, Mapping) or "instruction" not in payload:
                        raise ValueError("JSON body must contain an 'instruction' field")
                    instruction = payload["instruction"]
                else:
                    instruction = body
                updated = service.set_instruction(str(instruction))
            except (UnicodeDecodeError, json.JSONDecodeError, TypeError, ValueError) as exc:
                self._send_json(400, {"error": str(exc)})
                return
            self._send_json(200, {"instruction": updated})

        do_POST = do_PUT

        def log_message(self, format: str, *args: Any) -> None:
            LOGGER.info("Instruction HTTP %s - %s", self.address_string(), format % args)

    return Handler


class InstructionHttpServer:
    def __init__(
        self,
        service: VLACARXSingleArmService,
        *,
        host: str,
        port: int,
    ):
        self._server = ThreadingHTTPServer(
            (host, int(port)),
            _instruction_http_handler(service),
        )
        self._server.daemon_threads = True
        self._thread = threading.Thread(
            target=self._server.serve_forever,
            name="instruction-http-server",
            daemon=True,
        )

    @property
    def address(self) -> tuple[str, int]:
        host, port = self._server.server_address[:2]
        return str(host), int(port)

    def start(self) -> None:
        self._thread.start()
        LOGGER.info(
            "Instruction HTTP API listening on http://%s:%d",
            *self.address,
        )

    def close(self) -> None:
        self._server.shutdown()
        self._server.server_close()
        self._thread.join(timeout=2.0)


def _configure_zmq_transport(socket: zmq.Socket) -> None:
    socket.setsockopt(zmq.LINGER, 0)
    if hasattr(zmq, "MAXMSGSIZE"):
        socket.setsockopt(zmq.MAXMSGSIZE, MAX_RPC_MESSAGE_BYTES)
    reconnect_options = {
        "RECONNECT_IVL": 250,
        "RECONNECT_IVL_MAX": 2000,
        "TCP_KEEPALIVE": 1,
        "TCP_KEEPALIVE_IDLE": 10,
        "TCP_KEEPALIVE_INTVL": 5,
        "TCP_KEEPALIVE_CNT": 3,
        "HEARTBEAT_IVL": 2000,
        "HEARTBEAT_TIMEOUT": 6000,
        "HEARTBEAT_TTL": 10000,
    }
    for option_name, value in reconnect_options.items():
        if hasattr(zmq, option_name):
            socket.setsockopt(getattr(zmq, option_name), value)


def _open_zmq_socket(
    context: zmq.Context,
    *,
    connection_mode: str,
    bind_host: str,
    port: int,
    connect_host: str,
    connect_port: int,
) -> tuple[zmq.Socket, str]:
    socket = context.socket(zmq.REP)
    _configure_zmq_transport(socket)
    if connection_mode == "bind":
        endpoint = f"tcp://{bind_host}:{port}"
        socket.bind(endpoint)
    elif connection_mode == "connect":
        endpoint = f"tcp://{connect_host}:{connect_port}"
        socket.connect(endpoint)
    else:
        socket.close(linger=0)
        raise ValueError(f"Unsupported connection_mode: {connection_mode}")
    return socket, endpoint


def serve(
    service: VLACARXSingleArmService,
    *,
    connection_mode: str,
    bind_host: str,
    port: int,
    connect_host: str,
    connect_port: int,
    rpc_codec: str = DEFAULT_RPC_CODEC,
) -> None:
    context = zmq.Context()
    socket, endpoint = _open_zmq_socket(
        context,
        connection_mode=connection_mode,
        bind_host=bind_host,
        port=port,
        connect_host=connect_host,
        connect_port=connect_port,
    )
    if connection_mode == "bind":
        LOGGER.info("VLAC ARX single-arm service direct-bind mode listening on %s", endpoint)
    else:
        LOGGER.info("VLAC ARX single-arm service reverse-connect mode connecting to %s", endpoint)

    def rebuild_socket(reason: str, exc: zmq.ZMQError) -> zmq.Socket:
        LOGGER.warning("%s; rebuilding REP socket: %s", reason, exc)
        socket.close(linger=0)
        time.sleep(0.25)
        rebuilt, _ = _open_zmq_socket(
            context,
            connection_mode=connection_mode,
            bind_host=bind_host,
            port=port,
            connect_host=connect_host,
            connect_port=connect_port,
        )
        return rebuilt

    try:
        while True:
            try:
                raw = socket.recv()
            except zmq.ZMQError as exc:
                socket = rebuild_socket("ZMQ receive interrupted", exc)
                continue

            try:
                request = decode_message(
                    raw,
                    codec=rpc_codec,
                )
                if not isinstance(request, Mapping):
                    raise ValueError(f"Request must be a mapping, got {type(request).__name__}")
                result = service.handle_request(request)
                response = ok(result)
            except Exception as exc:  # noqa: BLE001 - robot errors must be reported over REP.
                LOGGER.exception("Request failed")
                response = err(exc)
            try:
                socket.send(
                    encode_message(
                        response,
                        codec=rpc_codec,
                    )
                )
            except zmq.ZMQError as exc:
                socket = rebuild_socket("ZMQ response failed", exc)
    finally:
        socket.close(linger=0)
        context.term()
        service.close(reset_robot=True)


def camera_preview_label(camera_name: str, camera_mapping: Mapping[str, Any]) -> str:
    camera_config = camera_mapping.get(camera_name)
    if isinstance(camera_config, Mapping):
        index_or_path = camera_config.get("index_or_path", camera_config.get("index"))
        if index_or_path is not None:
            return f"{camera_name}: /dev/video{index_or_path}" if isinstance(index_or_path, int) else f"{camera_name}: {index_or_path}"
    return camera_name


def build_robot_controller(args: argparse.Namespace, camera_mapping: Mapping[str, Any]) -> Any:
    if args.dry_run:
        return DryRunRobotController(
            instruction=args.instruction,
            control_freq=args.control_freq,
            interpolation_steps=args.interpolation_steps,
            smoothing_alpha=args.smoothing_alpha,
            chunk_action_mode=args.chunk_action_mode,
        )
    return PortableARXRobotController(
        can_name=args.can_name,
        camera_mapping=camera_mapping,
        model_type=args.model_type,
        control_freq=args.control_freq,
        interpolation_steps=args.interpolation_steps,
        smoothing_alpha=args.smoothing_alpha,
        chunk_action_mode=args.chunk_action_mode,
        camera_warmup_frames=args.camera_warmup_frames,
        camera_warmup_delay=args.camera_warmup_delay,
        camera_reset_flush_frames=args.camera_reset_flush_frames,
        camera_auto_reconnect=args.camera_auto_reconnect,
        camera_read_retries=args.camera_read_retries,
        camera_reconnect_attempts=args.camera_reconnect_attempts,
        camera_reconnect_delay_sec=args.camera_reconnect_delay_sec,
    )


def build_task_status(args: argparse.Namespace) -> Any:
    if not args.task_status_provider:
        return TaskStatus()
    provider_cls = import_object(args.task_status_provider)
    provider_config = load_mapping(args.task_status_config)
    return provider_cls(**provider_config)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="VLAC ARX single-arm robot ZMQ REP service")
    parser.add_argument("--robot-id", default="arx_singlearm")
    parser.add_argument("--connection-mode", choices=["bind", "connect"], default="bind")
    parser.add_argument("--bind-host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7000)
    parser.add_argument(
        "--connect-host",
        default="127.0.0.1",
        help="Trainer host when --connection-mode connect (override via CLI or config/robot.local.env)",
    )
    parser.add_argument("--connect-port", type=int, default=7000)
    parser.add_argument("--instruction-http-host", default="127.0.0.1")
    parser.add_argument(
        "--instruction-http-port",
        type=int,
        default=7001,
        help="HTTP port for reading/updating the instruction; 0 disables the API",
    )
    parser.add_argument(
        "--rpc-codec",
        choices=RPC_CODECS,
        default=DEFAULT_RPC_CODEC,
        help="pickle matches VLARLKit; msgpack requires a compatible peer",
    )
    parser.add_argument("--dry-run", action="store_true", help="Use hardware-free fake robot data for smoke tests")

    parser.add_argument("--can-name", default="can1")
    parser.add_argument("--model-type", type=int, default=0)
    parser.add_argument("--control-freq", type=int, default=30)
    parser.add_argument("--interpolation-steps", type=int, default=3)
    parser.add_argument("--smoothing-alpha", type=float, default=0.2, help="EMA alpha for first 6 motion dims; 1.0 disables smoothing")
    parser.add_argument(
        "--chunk-action-mode",
        choices=CHUNK_ACTION_MODES,
        default=DEFAULT_CHUNK_ACTION_MODE,
        help="How pose deltas inside chunk_step are interpreted",
    )
    parser.add_argument("--camera-warmup-frames", type=int, default=30)
    parser.add_argument("--camera-warmup-delay", type=float, default=0.03)
    parser.add_argument(
        "--camera-auto-reconnect",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Automatically reopen an OpenCV camera after read failures",
    )
    parser.add_argument(
        "--camera-read-retries",
        type=int,
        default=2,
        help="Extra reads to try before reopening a camera",
    )
    parser.add_argument(
        "--camera-reconnect-attempts",
        type=int,
        default=20,
        help="Maximum reopen attempts after a camera disconnects",
    )
    parser.add_argument(
        "--camera-reconnect-delay-sec",
        type=float,
        default=0.5,
        help="Delay between camera reopen attempts",
    )
    parser.add_argument(
        "--camera-reset-flush-frames",
        type=int,
        default=8,
        help="Discard this many buffered frames after reset confirmation before observing",
    )
    parser.add_argument(
        "--robot.cameras",
        dest="robot_cameras",
        default=None,
        help="JSON/YAML camera mapping or path. Required unless --dry-run is used.",
    )

    parser.add_argument("--main-camera", default="front")
    parser.add_argument("--wrist-camera", default="wrist", help="Single wrist camera name")
    parser.add_argument("--camera-preview-path", default="logs/camera_preview.jpg")
    parser.add_argument("--state-dim", type=int, default=7)
    parser.add_argument("--input-bgr", action="store_true", help="Convert input BGR images to required RGB output")
    parser.add_argument(
        "--instruction",
        default=DEFAULT_INSTRUCTION,
        help="Fallback task instruction if observations do not include one",
    )

    parser.add_argument("--control-mode", choices=["pose", "absolute_joint"], default="pose")
    parser.add_argument("--rtc-inference-delay", type=int, default=4, help="RTC metadata only; real RTC execution is disabled")
    parser.add_argument("--rtc-execute-horizon", type=int, default=6, help="RTC metadata only; real RTC execution is disabled")
    parser.add_argument(
        "--video-reward-recording",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Record timestamped 2Hz episode frames for server-side VLM reward inference",
    )
    parser.add_argument("--video-reward-sample-hz", type=float, default=2.0)
    parser.add_argument("--video-reward-output-dir", default="logs/vlm_reward_episodes")
    parser.add_argument("--video-reward-camera", choices=["main_image", "wrist_image"], default="main_image")
    parser.add_argument(
        "--raw-video-recording",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Write a continuous synchronized local H.264 rollout MP4",
    )
    parser.add_argument("--raw-video-fps", type=float, default=30.0)
    parser.add_argument("--raw-video-output-dir", default="logs/raw_rollout_videos")
    parser.add_argument(
        "--raw-video-camera",
        choices=["main_image", "wrist_image"],
        default="main_image",
    )
    parser.add_argument(
        "--oopsie-recording",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Record synchronized Oopsie v1 HDF5 plus main/wrist H.264 MP4 files",
    )
    parser.add_argument("--oopsie-output-dir", default="logs/oopsie_rollouts")
    parser.add_argument(
        "--oopsie-lab-id",
        default=os.environ.get("OOPSIE_LAB_ID", ""),
        help="Registered Oopsie lab id (or OOPSIE_LAB_ID)",
    )
    parser.add_argument(
        "--oopsie-operator-name",
        default=os.environ.get("OOPSIE_OPERATOR_NAME", ""),
        help="Human operator name (or OOPSIE_OPERATOR_NAME)",
    )
    parser.add_argument(
        "--oopsie-policy-name",
        default="openpi_pi05_dsrl",
        help="Policy identifier embedded in the Oopsie robot profile",
    )
    parser.add_argument(
        "--reset-user-confirmation-required",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Wait for an operator to press Enter after reset/home before observing the initial state",
    )
    parser.add_argument(
        "--reset-user-confirmation-timeout-sec",
        type=float,
        default=1200.0,
        help="Auto-confirm after this many seconds; 0 waits indefinitely for Enter",
    )
    parser.add_argument("--reset-user-confirmation-prompt", default=None)
    parser.add_argument(
        "--operator-episode-control",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            "Enable terminal Enter-to-success and max-step success/failure labels "
            "for Oopsie episode annotations"
        ),
    )

    parser.add_argument("--task-status-provider", default=None, help="Optional module:Class for reward/truncation")
    parser.add_argument("--task-status-config", default=None, help="JSON/YAML mapping or path for task status provider")
    parser.add_argument("--log-level", default="INFO")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    logging.basicConfig(
        level=getattr(logging, args.log_level.upper(), logging.INFO),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    if not args.dry_run and not args.robot_cameras:
        raise SystemExit("--robot.cameras is required unless --dry-run is used")
    if not 0.0 < args.smoothing_alpha <= 1.0:
        raise SystemExit("--smoothing-alpha must be in (0, 1]")
    if args.rtc_inference_delay < 0:
        raise SystemExit("--rtc-inference-delay must be >= 0")
    if args.rtc_execute_horizon < 1:
        raise SystemExit("--rtc-execute-horizon must be >= 1")
    if args.rtc_execute_horizon < args.rtc_inference_delay:
        raise SystemExit("--rtc-execute-horizon must be >= --rtc-inference-delay")
    if args.video_reward_sample_hz <= 0.0:
        raise SystemExit("--video-reward-sample-hz must be > 0")
    if not np.isfinite(args.raw_video_fps) or args.raw_video_fps <= 0.0:
        raise SystemExit("--raw-video-fps must be finite and > 0")
    if not args.raw_video_output_dir.strip():
        raise SystemExit("--raw-video-output-dir must not be empty")
    if args.raw_video_recording and not np.isclose(
        args.raw_video_fps,
        float(args.control_freq),
    ):
        raise SystemExit(
            "--raw-video-fps must equal --control-freq when recording is enabled"
        )
    if args.operator_episode_control and not args.oopsie_recording:
        raise SystemExit(
            "--operator-episode-control requires --oopsie-recording; refusing "
            "to accept human labels without synchronized Oopsie persistence"
        )
    try:
        OopsieRecordingConfig(
            enabled=args.oopsie_recording,
            output_dir=args.oopsie_output_dir,
            lab_id=args.oopsie_lab_id,
            operator_name=args.oopsie_operator_name,
            policy_name=args.oopsie_policy_name,
        )
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    if args.camera_reset_flush_frames < 0:
        raise SystemExit("--camera-reset-flush-frames must be >= 0")
    if args.camera_read_retries < 0:
        raise SystemExit("--camera-read-retries must be >= 0")
    if args.camera_reconnect_attempts < 0:
        raise SystemExit("--camera-reconnect-attempts must be >= 0")
    if (
        not np.isfinite(args.camera_reconnect_delay_sec)
        or args.camera_reconnect_delay_sec < 0.0
    ):
        raise SystemExit("--camera-reconnect-delay-sec must be finite and >= 0")
    if (
        not np.isfinite(args.reset_user_confirmation_timeout_sec)
        or args.reset_user_confirmation_timeout_sec < 0.0
    ):
        raise SystemExit(
            "--reset-user-confirmation-timeout-sec must be finite and >= 0"
        )
    if not 0 <= args.instruction_http_port <= 65535:
        raise SystemExit("--instruction-http-port must be between 0 and 65535")
    camera_mapping = load_mapping(args.robot_cameras)
    LOGGER.info("RPC codec=%s", args.rpc_codec)
    if args.rpc_codec == "pickle":
        LOGGER.warning(
            "Pickle RPC grants the connected peer code "
            "execution capability; use only on a trusted isolated network"
        )
    LOGGER.info(
        "Motion smoothing alpha=%s, interpolation_steps=%s, control_freq=%s Hz, chunk_action_mode=%s",
        args.smoothing_alpha,
        args.interpolation_steps,
        args.control_freq,
        args.chunk_action_mode,
    )
    LOGGER.info(
        "RTC execution disabled; metadata inference_delay=%s execute_horizon=%s",
        args.rtc_inference_delay,
        args.rtc_execute_horizon,
    )
    LOGGER.info(
        "Shutdown safety: reset/home before exit, protect mode disabled, home wait timeout=%ss",
        PortableARXRobotController.HOME_WAIT_TIMEOUT,
    )
    LOGGER.info(
        "Camera reconnect: enabled=%s read_retries=%d attempts=%d delay=%ss",
        args.camera_auto_reconnect,
        args.camera_read_retries,
        args.camera_reconnect_attempts,
        args.camera_reconnect_delay_sec,
    )

    wrist_camera = args.wrist_camera.strip()
    if not wrist_camera:
        raise SystemExit("--wrist-camera must not be empty")

    service = VLACARXSingleArmService(
        robot_id=args.robot_id,
        robot=build_robot_controller(args, camera_mapping),
        observation_adapter=ObservationAdapter(
            ObservationConfig(
                main_camera=args.main_camera,
                wrist_camera=wrist_camera,
                expected_state_dim=args.state_dim,
                input_bgr=args.input_bgr,
            )
        ),
        action_adapter=ActionAdapter(
            ActionConfig(
                control_mode=args.control_mode,
            )
        ),
        task_status=build_task_status(args),
        instruction=args.instruction,
        rtc_config=RTCConfig(
            inference_delay=args.rtc_inference_delay,
            execute_horizon=args.rtc_execute_horizon,
        ),
        video_reward_config=VideoRewardConfig(
            enabled=args.video_reward_recording,
            sample_hz=args.video_reward_sample_hz,
            output_dir=args.video_reward_output_dir,
            camera=args.video_reward_camera,
        ),
        raw_video_config=RawVideoConfig(
            enabled=args.raw_video_recording,
            fps=args.raw_video_fps,
            output_dir=args.raw_video_output_dir,
            camera=args.raw_video_camera,
        ),
        oopsie_config=OopsieRecordingConfig(
            enabled=args.oopsie_recording,
            output_dir=args.oopsie_output_dir,
            lab_id=args.oopsie_lab_id,
            operator_name=args.oopsie_operator_name,
            policy_name=args.oopsie_policy_name,
        ),
        reset_user_confirmation_config=ResetUserConfirmationConfig(
            required=args.reset_user_confirmation_required,
            timeout_sec=args.reset_user_confirmation_timeout_sec,
            prompt=args.reset_user_confirmation_prompt,
        ),
        operator_episode_control=args.operator_episode_control,
    )
    instruction_http_server = None
    try:
        if args.instruction_http_port > 0:
            instruction_http_server = InstructionHttpServer(
                service,
                host=args.instruction_http_host,
                port=args.instruction_http_port,
            )
            instruction_http_server.start()
        render_camera_preview(
            service,
            preview_path=args.camera_preview_path,
            main_label=camera_preview_label(args.main_camera, camera_mapping),
            wrist_label=camera_preview_label(wrist_camera, camera_mapping),
        )
        serve(
            service,
            connection_mode=args.connection_mode,
            bind_host=args.bind_host,
            port=args.port,
            connect_host=args.connect_host,
            connect_port=args.connect_port,
            rpc_codec=args.rpc_codec,
        )
    except KeyboardInterrupt:
        LOGGER.info("Interrupted, shutting down")
        time.sleep(0.1)
        service.close(reset_robot=True)
    finally:
        if instruction_http_server is not None:
            instruction_http_server.close()


if __name__ == "__main__":
    main()

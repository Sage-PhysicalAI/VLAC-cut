"""Streaming Oopsie Data v1 exporter for ARX single-arm rollouts.

The module intentionally has no dependency on the Oopsie package at runtime;
it writes the documented ``oopsiedata_format_v1`` layout directly.  Use the
official ``oopsie-data validate`` command before upload.
"""

from __future__ import annotations

import json
import math
import os
import select
import shutil
import subprocess
import time
import uuid
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import numpy as np


CANONICAL_ACTION_KEYS = (
    "joint_position",
    "joint_velocity",
    "cartesian_position",
    "cartesian_velocity",
    "base_position",
    "base_velocity",
    "gripper_velocity",
    "gripper_position",
    "gripper_binary",
)


@dataclass(frozen=True)
class OopsieRolloutConfig:
    output_dir: str
    lab_id: str
    operator_name: str
    policy_name: str
    robot_name: str = "ARX X5"
    gripper_name: str = "ARX X5 gripper"
    control_freq: int = 30
    joint_names: tuple[str, ...] = tuple(f"joint_{i}" for i in range(1, 7))
    camera_names: tuple[str, ...] = ("main_image", "wrist_image")
    controller: str = "cartesian_position"
    ffmpeg_exe: str | None = None
    validate_constraints: bool = True

    def __post_init__(self) -> None:
        for field_name in (
            "output_dir",
            "lab_id",
            "operator_name",
            "policy_name",
            "robot_name",
            "gripper_name",
        ):
            if not str(getattr(self, field_name)).strip():
                raise ValueError(f"{field_name} must not be empty")
        if self.lab_id == "your_lab_id":
            raise ValueError("lab_id must be the registered Oopsie lab id")
        if (
            "/" in self.operator_name
            or "\x00" in self.operator_name
            or self.operator_name.strip() in (".", "..")
        ):
            raise ValueError("operator_name must be one HDF5 group name without '/'")
        if int(self.control_freq) < 1:
            raise ValueError("control_freq must be >= 1")
        if len(self.joint_names) != 6:
            raise ValueError("ARX X5 joint_names must contain six arm joints")
        if tuple(self.camera_names) != ("main_image", "wrist_image"):
            raise ValueError(
                "ARX exporter camera_names must be ('main_image', 'wrist_image')"
            )


def _ffmpeg_executable(explicit: str | None = None) -> str:
    if explicit:
        return str(explicit)
    try:
        import imageio_ffmpeg  # type: ignore

        return str(imageio_ffmpeg.get_ffmpeg_exe())
    except ImportError as exc:
        raise RuntimeError(
            "H.264 recording requires imageio-ffmpeg; install `imageio-ffmpeg`"
        ) from exc


class H264VideoWriter:
    """Stream RGB24 frames to browser-compatible H.264/yuv420p MP4."""

    def __init__(
        self,
        path: Path | str,
        *,
        fps: float,
        frame_shape: Sequence[int],
        ffmpeg_exe: str | None = None,
    ) -> None:
        self.path = Path(path)
        self.fps = float(fps)
        shape = tuple(int(value) for value in frame_shape)
        if len(shape) != 3 or shape[2] != 3:
            raise ValueError(f"frame_shape must be HxWx3, got {shape}")
        self.height, self.width, _ = shape
        if self.width % 2 or self.height % 2:
            raise ValueError("H.264 yuv420p requires even frame width and height")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        executable = _ffmpeg_executable(ffmpeg_exe)
        command = [
            executable,
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s:v",
            f"{self.width}x{self.height}",
            "-r",
            f"{self.fps:g}",
            "-i",
            "-",
            "-an",
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(self.path),
        ]
        try:
            self._process = subprocess.Popen(
                command,
                stdin=subprocess.PIPE,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
                bufsize=0,
            )
        except OSError as exc:
            raise RuntimeError(f"Failed to start ffmpeg at {executable!r}: {exc}") from exc
        self._closed = False
        self.frame_count = 0
        if self._process.stdin is None:
            self._process.kill()
            self._process.wait()
            raise RuntimeError("ffmpeg stdin is unavailable")
        self._stdin_fd = self._process.stdin.fileno()
        os.set_blocking(self._stdin_fd, False)

    def append(self, rgb: Any) -> None:
        if self._closed:
            raise RuntimeError("Cannot append to a closed H.264 writer")
        frame = np.asarray(rgb)
        expected = (self.height, self.width, 3)
        if frame.shape != expected:
            raise ValueError(f"Video frame shape changed: expected {expected}, got {frame.shape}")
        if frame.dtype != np.uint8:
            raise ValueError(f"Video frame must be uint8 RGB, got {frame.dtype}")
        try:
            self._write_with_timeout(
                memoryview(np.ascontiguousarray(frame)).cast("B"),
                timeout_sec=10.0,
            )
        except (BrokenPipeError, OSError, TimeoutError) as exc:
            # stderr.read() blocks while ffmpeg is alive. Stop the encoder
            # first so the timeout path itself cannot hang indefinitely.
            self._stop_failed_process()
            stderr = self._read_stderr()
            raise RuntimeError(f"ffmpeg video encode failed: {stderr or exc}") from exc
        self.frame_count += 1

    def _write_with_timeout(self, payload: memoryview, *, timeout_sec: float) -> None:
        """Write a full frame without permitting ffmpeg to hang the writer forever."""
        deadline = time.monotonic() + float(timeout_sec)
        offset = 0
        while offset < len(payload):
            remaining = deadline - time.monotonic()
            if remaining <= 0.0:
                raise TimeoutError(
                    f"timed out writing one RGB frame to ffmpeg after {timeout_sec:.1f}s"
                )
            _, writable, _ = select.select([], [self._stdin_fd], [], remaining)
            if not writable:
                raise TimeoutError(
                    f"timed out writing one RGB frame to ffmpeg after {timeout_sec:.1f}s"
                )
            try:
                written = os.write(self._stdin_fd, payload[offset:])
            except BlockingIOError:
                continue
            if written <= 0:
                raise BrokenPipeError("ffmpeg stdin closed while writing a frame")
            offset += written

    def _stop_failed_process(self) -> None:
        if self._process.stdin is not None:
            try:
                self._process.stdin.close()
            except OSError:
                pass
        if self._process.poll() is None:
            self._process.terminate()
            try:
                self._process.wait(timeout=3.0)
            except subprocess.TimeoutExpired:
                self._process.kill()
                self._process.wait()

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self._process.stdin is not None:
            try:
                self._process.stdin.close()
            except OSError:
                pass
        try:
            return_code = self._process.wait(timeout=30.0)
        except subprocess.TimeoutExpired as exc:
            self._process.kill()
            self._process.wait()
            stderr = self._read_stderr()
            self._close_stderr()
            raise RuntimeError(
                f"ffmpeg video encode did not finish within 30 seconds: {stderr}"
            ) from exc
        stderr = self._read_stderr()
        self._close_stderr()
        if return_code != 0:
            raise RuntimeError(
                f"ffmpeg video encode failed with exit code {return_code}: {stderr}"
            )
        if self.frame_count and (not self.path.is_file() or self.path.stat().st_size == 0):
            raise RuntimeError(f"ffmpeg produced no playable video at {self.path}")

    def abort(self) -> None:
        if not self._closed:
            self._closed = True
            if self._process.stdin is not None:
                try:
                    self._process.stdin.close()
                except OSError:
                    pass
            try:
                self._process.terminate()
                self._process.wait(timeout=3.0)
            except Exception:
                self._process.kill()
                self._process.wait()
        self._close_stderr()
        self.path.unlink(missing_ok=True)

    def _read_stderr(self) -> str:
        if self._process.stderr is None:
            return ""
        try:
            return self._process.stderr.read().decode("utf-8", errors="replace").strip()
        except Exception:
            return ""

    def _close_stderr(self) -> None:
        if self._process.stderr is not None:
            try:
                self._process.stderr.close()
            except OSError:
                pass


def xyzrpy_to_xyzw(pose: Any) -> np.ndarray:
    values = np.asarray(pose, dtype=np.float64).reshape(-1)
    if values.shape != (6,):
        raise ValueError(f"Cartesian pose must be XYZRPY (6,), got {values.shape}")
    if not np.all(np.isfinite(values)):
        raise ValueError("Cartesian pose contains NaN or Inf")
    x_angle, y_angle, z_angle = values[3:]
    cx, sx = math.cos(x_angle / 2.0), math.sin(x_angle / 2.0)
    cy, sy = math.cos(y_angle / 2.0), math.sin(y_angle / 2.0)
    cz, sz = math.cos(z_angle / 2.0), math.sin(z_angle / 2.0)
    quaternion = np.array(
        [
            sx * cy * cz - cx * sy * sz,
            cx * sy * cz + sx * cy * sz,
            cx * cy * sz - sx * sy * cz,
            cx * cy * cz + sx * sy * sz,
        ],
        dtype=np.float64,
    )
    quaternion /= np.linalg.norm(quaternion)
    return np.concatenate([values[:3], quaternion])


class OopsieRolloutExporter:
    def __init__(self, config: OopsieRolloutConfig) -> None:
        self.config = config
        self.active = False
        self.sample_count = 0
        self._episode_id = ""
        self._instruction = ""
        self._timestamp = 0.0
        self._partial_dir: Path | None = None
        self._writers: dict[str, H264VideoWriter] = {}
        self._frame_shapes: dict[str, tuple[int, int, int]] = {}
        self._states: dict[str, list[np.ndarray]] = {}
        self._actions: dict[str, list[np.ndarray]] = {}
        self._last_result: dict[str, Any] | None = None

    def start(
        self,
        *,
        episode_id: str,
        language_instruction: str,
        timestamp: float | None = None,
    ) -> None:
        if self.active:
            raise RuntimeError("An Oopsie episode is already active")
        episode_id = str(episode_id).strip()
        instruction = str(language_instruction).strip()
        if not episode_id or not instruction:
            raise ValueError("episode_id and language_instruction must not be empty")
        try:
            import h5py  # noqa: F401  # type: ignore
        except ImportError as exc:
            raise RuntimeError("Oopsie HDF5 export requires h5py; install `h5py`") from exc
        ffmpeg_exe = _ffmpeg_executable(self.config.ffmpeg_exe)
        if not Path(ffmpeg_exe).is_file() or not os.access(ffmpeg_exe, os.X_OK):
            raise RuntimeError(f"ffmpeg executable is not usable: {ffmpeg_exe}")
        output = Path(self.config.output_dir)
        output.mkdir(parents=True, exist_ok=True)
        completed_names = [output / f"{episode_id}.h5"] + [
            output / f"{episode_id}_{camera}.mp4"
            for camera in self.config.camera_names
        ]
        collisions = [path for path in completed_names if path.exists()]
        if collisions:
            raise FileExistsError(
                "Oopsie episode output already exists; refusing to overwrite: "
                + ", ".join(str(path) for path in collisions)
            )
        partial = output / f".{episode_id}.partial.{uuid.uuid4().hex}"
        partial.mkdir(exist_ok=False)
        self._episode_id = episode_id
        self._instruction = instruction
        self._timestamp = time.time() if timestamp is None else float(timestamp)
        self._partial_dir = partial
        self._writers = {}
        self._frame_shapes = {}
        self._states = {
            "cartesian_position": [],
            "joint_position": [],
            "gripper_position": [],
        }
        self._actions = {"cartesian_position": [], "gripper_position": []}
        self.sample_count = 0
        self._last_result = None
        self.active = True

    def prepare(self, *, main_image: Any, wrist_image: Any) -> None:
        """Validate both streams and start encoders before any robot action."""
        if not self.active or self._partial_dir is None:
            raise RuntimeError("No active Oopsie episode")
        images = {
            "main_image": self._validate_image(main_image, "main_image"),
            "wrist_image": self._validate_image(wrist_image, "wrist_image"),
        }
        if self._frame_shapes:
            for camera, image in images.items():
                if image.shape != self._frame_shapes[camera]:
                    raise ValueError(
                        f"{camera} resolution changed from "
                        f"{self._frame_shapes[camera]} to {image.shape}"
                    )
            return
        writers: dict[str, H264VideoWriter] = {}
        try:
            for camera in self.config.camera_names:
                self._frame_shapes[camera] = images[camera].shape
                writers[camera] = H264VideoWriter(
                    self._partial_dir / f"{self._episode_id}_{camera}.mp4",
                    fps=float(self.config.control_freq),
                    frame_shape=self._frame_shapes[camera],
                    ffmpeg_exe=self.config.ffmpeg_exe,
                )
            self._writers = writers
        except Exception:
            for writer in writers.values():
                writer.abort()
            self.abort("video encoder setup failed")
            raise

    def record_sample(
        self,
        *,
        main_image: Any,
        wrist_image: Any,
        cartesian_state: Any,
        joint_position: Any,
        executed_absolute_target: Any,
    ) -> None:
        if not self.active or self._partial_dir is None:
            raise RuntimeError("No active Oopsie episode")
        images = {
            "main_image": self._validate_image(main_image, "main_image"),
            "wrist_image": self._validate_image(wrist_image, "wrist_image"),
        }
        state = self._finite_vector(cartesian_state, 7, "cartesian_state")
        joints = self._finite_vector(joint_position, 6, "joint_position")
        target = self._finite_vector(
            executed_absolute_target,
            7,
            "executed_absolute_target",
        )
        state_pose = xyzrpy_to_xyzw(state[:6])
        action_pose = xyzrpy_to_xyzw(target[:6])

        if not self._frame_shapes:
            self.prepare(main_image=images["main_image"], wrist_image=images["wrist_image"])
        else:
            for camera, image in images.items():
                if image.shape != self._frame_shapes[camera]:
                    raise ValueError(
                        f"{camera} resolution changed from "
                        f"{self._frame_shapes[camera]} to {image.shape}"
                    )

        # Validate every value before any sink is mutated.  A native encoder
        # failure can still interrupt the pair; finalize then aborts all output.
        for camera in self.config.camera_names:
            self._writers[camera].append(images[camera])
        self._states["cartesian_position"].append(state_pose)
        self._states["joint_position"].append(joints)
        self._states["gripper_position"].append(state[6:].copy())
        self._actions["cartesian_position"].append(action_pose)
        self._actions["gripper_position"].append(target[6:].copy())
        self.sample_count += 1

    def finalize(
        self,
        *,
        success: bool | None = None,
        annotator_name: str | None = None,
        outcome: str | None = None,
        episode_description: str = "",
        failure_category: Sequence[str] = (),
        severity: str = "",
        additional_notes: str = "",
    ) -> dict[str, Any]:
        if not self.active:
            if self._last_result is None:
                raise RuntimeError("No Oopsie episode has been recorded")
            return dict(self._last_result)
        if success is None:
            self.abort("episode has no explicit human success/failure label")
            raise ValueError(
                "Oopsie upload requires an explicit success/failure annotation"
            )
        if self.sample_count == 0:
            self.abort("episode has no synchronized samples")
            raise ValueError("Cannot finalize an empty Oopsie episode")
        cardinalities = {
            *(len(values) for values in self._states.values()),
            *(len(values) for values in self._actions.values()),
            *(writer.frame_count for writer in self._writers.values()),
        }
        if cardinalities != {self.sample_count}:
            self.abort("video/state/action sample counts are not synchronized")
            raise RuntimeError(
                "Oopsie video/state/action sample counts differ: "
                f"expected {self.sample_count}, observed {sorted(cardinalities)}"
            )
        if self.config.validate_constraints:
            duration_sec = self.sample_count / float(self.config.control_freq)
            if not 1.0 <= duration_sec <= 600.0:
                self.abort("episode duration is outside Oopsie limits")
                raise ValueError(
                    f"Oopsie episode duration {duration_sec:.3f}s is outside "
                    "the required [1, 600] second range"
                )
        partial = self._partial_dir
        assert partial is not None
        published_paths: list[Path] = []
        try:
            for writer in self._writers.values():
                writer.close()
            h5_partial = partial / f"{self._episode_id}.h5"
            self._write_h5(
                h5_partial,
                success=success,
                annotator_name=annotator_name,
                outcome=outcome,
                episode_description=episode_description,
                failure_category=failure_category,
                severity=severity,
                additional_notes=additional_notes,
            )
            output = Path(self.config.output_dir)
            final_paths: dict[str, str] = {}
            for camera in self.config.camera_names:
                source = partial / f"{self._episode_id}_{camera}.mp4"
                destination = output / source.name
                os.replace(source, destination)
                published_paths.append(destination)
                final_paths[camera] = str(destination.resolve())
            final_h5 = output / f"{self._episode_id}.h5"
            os.replace(h5_partial, final_h5)
            published_paths.append(final_h5)
            partial.rmdir()
        except Exception:
            for published_path in reversed(published_paths):
                published_path.unlink(missing_ok=True)
            self.abort("finalize failed")
            raise
        self.active = False
        self._last_result = {
            "complete": True,
            "episode_id": self._episode_id,
            "sample_count": int(self.sample_count),
            "h5_path": str(final_h5.resolve()),
            "video_paths": final_paths,
        }
        return dict(self._last_result)

    def abort(self, reason: str = "aborted") -> None:
        _ = reason
        for writer in self._writers.values():
            try:
                writer.abort()
            except Exception:
                pass
        if self._partial_dir is not None:
            shutil.rmtree(self._partial_dir, ignore_errors=True)
        self.active = False

    def _write_h5(
        self,
        path: Path,
        *,
        success: bool | None,
        annotator_name: str | None,
        outcome: str | None,
        episode_description: str,
        failure_category: Sequence[str],
        severity: str,
        additional_notes: str,
    ) -> None:
        try:
            import h5py  # type: ignore
        except ImportError as exc:
            raise RuntimeError("Oopsie HDF5 export requires h5py; install `h5py`") from exc
        profile = {
            "policy_name": self.config.policy_name,
            "robot_name": self.config.robot_name,
            "gripper_name": self.config.gripper_name,
            "is_biarm": False,
            "uses_mobile_base": False,
            "control_freq": int(self.config.control_freq),
            "camera_names": list(self.config.camera_names),
            "robot_state_keys": [
                "cartesian_position",
                "joint_position",
                "gripper_position",
            ],
            "robot_state_joint_names": list(self.config.joint_names),
            "action_space": ["cartesian_position", "gripper_position"],
            "action_joint_names": None,
            # Arrays are already normalized to scalar-last xyzw before HDF5
            # serialization, so the embedded profile must describe that stored
            # representation (not the ARX controller's source XYZRPY form).
            "orientation_representation": "quat",
            "robot_state_orientation_representation": "quat",
            "controller": self.config.controller,
            "gains": None,
            "intrinsic_calibration_matrix": None,
            "extrinsic_calibration_matrix": None,
        }
        string_dtype = h5py.string_dtype(encoding="utf-8")
        with h5py.File(path, "w") as episode:
            episode.attrs["schema"] = "oopsiedata_format_v1"
            episode.attrs["episode_id"] = self._episode_id
            episode.attrs["language_instruction"] = self._instruction
            episode.attrs["lab_id"] = self.config.lab_id
            episode.attrs["operator_name"] = self.config.operator_name
            episode.attrs["timestamp"] = float(self._timestamp)
            episode.attrs.create(
                "robot_profile",
                json.dumps(profile, ensure_ascii=False),
                dtype=string_dtype,
            )
            observations = episode.create_group("observations")
            video_paths = observations.create_group("video_paths")
            for camera in self.config.camera_names:
                video_paths.create_dataset(
                    camera,
                    data=f"{self._episode_id}_{camera}.mp4",
                    dtype=string_dtype,
                )
            robot_states = observations.create_group("robot_states")
            for key, values in self._states.items():
                robot_states.create_dataset(
                    key,
                    data=np.stack(values).astype(np.float64),
                    dtype=np.float64,
                )
            actions = episode.create_group("actions")
            for key in CANONICAL_ACTION_KEYS:
                if key in self._actions:
                    actions.create_dataset(
                        key,
                        data=np.stack(self._actions[key]).astype(np.float64),
                        dtype=np.float64,
                    )
                else:
                    actions.create_dataset(key, data=h5py.Empty(dtype=np.float64))
            if success is not None:
                annotator = (annotator_name or self.config.operator_name).strip()
                resolved_outcome = outcome or ("success" if success else "failure")
                annotation = episode.create_group("episode_annotations").create_group(
                    annotator
                )
                annotation.attrs["schema"] = "oopsie_failure_taxonomy_v2"
                annotation.attrs["source"] = "human"
                annotation.attrs["timestamp"] = datetime.now(timezone.utc).isoformat()
                annotation.attrs["taxonomy_schema"] = "oopsiedata_taxonomy_schema_v2"
                annotation.attrs["episode_description"] = str(episode_description)
                annotation.attrs["additional_notes"] = str(additional_notes)
                annotation.attrs["success"] = 1.0 if success else 0.0
                annotation.attrs["taxonomy"] = json.dumps(
                    {
                        "outcome": resolved_outcome,
                        "failure_category": list(failure_category),
                        "severity": str(severity),
                    },
                    ensure_ascii=False,
                )

    def _validate_image(self, image: Any, name: str) -> np.ndarray:
        frame = np.asarray(image)
        if frame.ndim != 3 or frame.shape[2] != 3:
            raise ValueError(f"{name} must be HxWx3 RGB, got {frame.shape}")
        if frame.dtype != np.uint8:
            raise ValueError(f"{name} must be uint8 RGB, got {frame.dtype}")
        if frame.shape[0] % 2 or frame.shape[1] % 2:
            raise ValueError(f"{name} width and height must be even for yuv420p")
        if self.config.validate_constraints and not all(
            180 <= int(side) <= 1280 for side in frame.shape[:2]
        ):
            raise ValueError(
                f"{name} resolution {frame.shape[1]}x{frame.shape[0]} is outside "
                "Oopsie's required 180..1280 pixels per side"
            )
        return np.ascontiguousarray(frame)

    @staticmethod
    def _finite_vector(value: Any, size: int, name: str) -> np.ndarray:
        vector = np.asarray(value, dtype=np.float64).reshape(-1)
        if vector.shape != (size,):
            raise ValueError(f"{name} must have shape ({size},), got {vector.shape}")
        if not np.all(np.isfinite(vector)):
            raise ValueError(f"{name} contains NaN or Inf")
        return vector

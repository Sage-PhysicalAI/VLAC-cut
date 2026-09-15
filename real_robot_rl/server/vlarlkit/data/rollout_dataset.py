from __future__ import annotations

import copy
import io
import json
import os
import shutil
import tempfile
import uuid
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any, Iterator

import imageio.v2 as imageio
import numpy as np
import torch
from PIL import Image

from vlarlkit.data.io_struct import RolloutResult


FORMAT_VERSION = 3
_ROLLOUT_VIDEO_FILENAME = "rollout_video.mp4"
_ROLLOUT_VIDEO_FRAMES_FILENAME = "rollout_video_frames.json"


@dataclass
class RolloutEpisode:
    rollout_result: RolloutResult
    rollout_info: dict[str, Any]
    dataset_id: str
    episode_id: str
    dataset_path: str | None = None
    reward_label_path: str | None = None
    metadata: dict[str, Any] | None = None


def _jsonable(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    return value


def _atomic_write_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
    os.close(fd)
    try:
        Path(tmp_path).write_text(
            json.dumps(_jsonable(value), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        os.replace(tmp_path, path)
    except BaseException:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
        raise


def _rollout_to_dict(rollout_result: RolloutResult) -> dict[str, Any]:
    return {
        field.name: copy.deepcopy(getattr(rollout_result, field.name))
        for field in fields(RolloutResult)
    }


def _rollout_from_dict(data: dict[str, Any]) -> RolloutResult:
    known_fields = {field.name for field in fields(RolloutResult)}
    return RolloutResult(**{key: value for key, value in data.items() if key in known_fields})


def _num_envs(rollout_result: RolloutResult) -> int:
    if not rollout_result.obs:
        raise ValueError("Cannot save an empty rollout result.")
    for value in rollout_result.obs[0].values():
        if isinstance(value, np.ndarray):
            return int(value.shape[0])
        if isinstance(value, list):
            return len(value)
    raise ValueError("Cannot infer num_envs from rollout observations.")


def _task_description(rollout_result: RolloutResult) -> str | None:
    if not rollout_result.obs:
        return None
    task_descriptions = rollout_result.obs[0].get("task_descriptions")
    if isinstance(task_descriptions, (list, tuple, np.ndarray)):
        if len(task_descriptions) == 0:
            return None
        return str(task_descriptions[0])
    if task_descriptions is None:
        return None
    return str(task_descriptions)


def _first_chunk_start(rollout_result: RolloutResult) -> float:
    for env_info in rollout_result.env_infos:
        robot_infos = env_info.get("robot_infos", []) if isinstance(env_info, dict) else []
        if not robot_infos or not isinstance(robot_infos[0], dict):
            continue
        trace = robot_infos[0].get("vlm_trace")
        chunk = trace.get("chunk") if isinstance(trace, dict) else None
        if isinstance(chunk, dict) and "timestamp_start_sec" in chunk:
            return float(chunk["timestamp_start_sec"])
    return 0.0


def _fallback_frames(
    rollout_result: RolloutResult,
    *,
    sample_hz: float,
) -> list[dict[str, Any]]:
    frames = []
    origin = _first_chunk_start(rollout_result)
    for index, obs in enumerate(rollout_result.obs):
        images = obs.get("main_images")
        if isinstance(images, np.ndarray):
            frames.append(
                {
                    "image": np.asarray(images[0]),
                    "timestamp_sec": origin + index / sample_hz,
                    "frame_index": index,
                }
            )
    if rollout_result.next_obs:
        images = rollout_result.next_obs[-1].get("main_images")
        if isinstance(images, np.ndarray):
            frames.append(
                {
                    "image": np.asarray(images[0]),
                    "timestamp_sec": origin + len(frames) / sample_hz,
                    "frame_index": len(frames),
                }
            )
    return frames


def _trace_frames(rollout_result: RolloutResult) -> tuple[list[dict[str, Any]], float | None]:
    frames = []
    sample_hz = None
    for env_info in rollout_result.env_infos:
        robot_infos = env_info.get("robot_infos", []) if isinstance(env_info, dict) else []
        if not robot_infos or not isinstance(robot_infos[0], dict):
            continue
        trace = robot_infos[0].get("vlm_trace")
        if not isinstance(trace, dict):
            continue
        if trace.get("sample_hz") is not None:
            sample_hz = float(trace["sample_hz"])
        for frame in trace.get("frames", []):
            if not isinstance(frame, dict):
                continue
            jpeg_bytes = frame.get("jpeg_bytes")
            if jpeg_bytes is None:
                continue
            frames.append(
                {
                    "image": np.asarray(Image.open(io.BytesIO(jpeg_bytes)).convert("RGB")),
                    "timestamp_sec": float(frame.get("timestamp_sec", len(frames))),
                    "frame_index": int(frame.get("frame_index", len(frames))),
                }
            )
    frames.sort(key=lambda item: (item["timestamp_sec"], item["frame_index"]))
    return frames, sample_hz


def _episode_time_bounds(
    rollout_result: RolloutResult,
) -> tuple[float | None, float | None]:
    starts = []
    ends = []
    for env_info in rollout_result.env_infos:
        robot_infos = env_info.get("robot_infos", []) if isinstance(env_info, dict) else []
        for robot_info in robot_infos:
            if not isinstance(robot_info, dict):
                continue
            trace = robot_info.get("vlm_trace")
            chunk = trace.get("chunk") if isinstance(trace, dict) else None
            if not isinstance(chunk, dict):
                continue
            if "timestamp_start_sec" in chunk:
                starts.append(float(chunk["timestamp_start_sec"]))
            if "timestamp_end_sec" in chunk:
                ends.append(float(chunk["timestamp_end_sec"]))
    return (min(starts) if starts else None, max(ends) if ends else None)


def _resample_frames(
    frames: list[dict[str, Any]],
    *,
    origin_sec: float,
    duration_sec: float,
    fps: float,
) -> tuple[list[dict[str, Any]], list[float]]:
    source_times = np.asarray(
        [float(frame["timestamp_sec"]) - origin_sec for frame in frames],
        dtype=np.float64,
    )
    last_regular_index = max(0, int(np.floor(duration_sec * fps + 1e-9)))
    timestamps = [index / fps for index in range(last_regular_index + 1)]
    if duration_sec - timestamps[-1] > 1e-6:
        timestamps.append(duration_sec)

    sampled_frames = []
    for timestamp_sec in timestamps:
        # Hold the latest observed image across policy-inference gaps. Selecting a
        # future frame here would make the archived video temporally non-causal.
        source_index = (
            int(np.searchsorted(source_times, timestamp_sec, side="right")) - 1
        )
        source_index = min(max(source_index, 0), len(frames) - 1)
        sampled_frames.append(frames[source_index])
    return sampled_frames, timestamps


def _encode_episode_video(
    rollout_result: RolloutResult,
    video_path: Path,
    timestamps_path: Path,
) -> dict[str, Any]:
    frames, sample_hz = _trace_frames(rollout_result)
    frame_source = "vlm_trace"
    if not frames:
        sample_hz = float(sample_hz or 2.0)
        frames = _fallback_frames(rollout_result, sample_hz=sample_hz)
        frame_source = "rollout_obs"

    if not frames:
        return {"path": None, "frame_source": "none", "fps": None, "frame_count": 0}

    if sample_hz is None:
        source_timestamps = [float(frame["timestamp_sec"]) for frame in frames]
        positive_deltas = np.diff(source_timestamps)
        positive_deltas = positive_deltas[positive_deltas > 1e-6]
        sample_hz = (
            float(1.0 / np.median(positive_deltas))
            if len(positive_deltas)
            else 2.0
        )
    fps = max(0.1, float(sample_hz))
    chunk_start, chunk_end = _episode_time_bounds(rollout_result)
    origin = min(
        float(frames[0]["timestamp_sec"]),
        chunk_start if chunk_start is not None else float("inf"),
    )
    episode_end = (
        chunk_end if chunk_end is not None else float(frames[-1]["timestamp_sec"])
    )
    duration_sec = max(0.0, episode_end - origin)
    sampled_frames, timestamps = _resample_frames(
        frames,
        origin_sec=origin,
        duration_sec=duration_sec,
        fps=fps,
    )

    with imageio.get_writer(
        str(video_path),
        fps=fps,
        codec="libx264",
        quality=8,
        macro_block_size=16,
    ) as writer:
        for frame in sampled_frames:
            writer.append_data(np.asarray(frame["image"], dtype=np.uint8))

    _atomic_write_json(
        timestamps_path,
        {
            "version": FORMAT_VERSION,
            "frame_source": frame_source,
            "fps": fps,
            "time_origin_sec": origin,
            "episode_duration_sec": duration_sec,
            "source_frame_count": len(frames),
            "frames": [
                {
                    "frame_index": index,
                    "timestamp_sec": timestamp,
                    "source_frame_index": int(frame["frame_index"]),
                    "source_timestamp_sec": max(
                        0.0,
                        float(frame["timestamp_sec"]) - origin,
                    ),
                }
                for index, (timestamp, frame) in enumerate(
                    zip(timestamps, sampled_frames, strict=True)
                )
            ],
        },
    )
    return {
        "path": video_path.name,
        "frame_source": frame_source,
        "fps": fps,
        "frame_count": len(sampled_frames),
        "source_frame_count": len(frames),
        "duration_sec": duration_sec,
        "time_origin_sec": origin,
    }


def _sanitize_vlm_traces(
    rollout_result: RolloutResult,
    *,
    video_path: Path | None,
    time_origin_sec: float,
    video_metadata: dict[str, Any] | None = None,
) -> None:
    for env_info in rollout_result.env_infos:
        robot_infos = env_info.get("robot_infos", []) if isinstance(env_info, dict) else []
        for robot_info in robot_infos:
            if not isinstance(robot_info, dict):
                continue
            trace = robot_info.get("vlm_trace")
            if not isinstance(trace, dict):
                continue
            trace.pop("frames", None)
            trace["manifest_path"] = None
            trace["video_path"] = str(video_path.resolve()) if video_path is not None else None
            if video_metadata is not None:
                trace["frame_source"] = video_metadata.get("frame_source")
                trace["frame_count"] = int(video_metadata.get("frame_count", 0))
                trace["source_frame_count"] = int(
                    video_metadata.get("source_frame_count", 0)
                )
                trace["video_duration_sec"] = float(
                    video_metadata.get("duration_sec", 0.0)
                )
            chunk = trace.get("chunk")
            if isinstance(chunk, dict):
                for key in ("timestamp_start_sec", "timestamp_end_sec"):
                    if key in chunk:
                        chunk[key] = max(0.0, float(chunk[key]) - time_origin_sec)


def _ensure_vlm_traces(
    rollout_result: RolloutResult,
    *,
    episode_id: str,
    fps: float,
) -> None:
    has_trace = any(
        isinstance(robot_info, dict)
        and isinstance(robot_info.get("vlm_trace"), dict)
        for env_info in rollout_result.env_infos
        if isinstance(env_info, dict)
        for robot_info in env_info.get("robot_infos", [])
    )
    if has_trace:
        return

    for step, env_info in enumerate(rollout_result.env_infos):
        if not isinstance(env_info, dict):
            continue
        robot_infos = env_info.setdefault("robot_infos", [{}])
        if not robot_infos:
            robot_infos.append({})
        robot_info = robot_infos[0]
        if not isinstance(robot_info, dict):
            robot_info = {}
            robot_infos[0] = robot_info
        executed_count = (
            int(np.asarray(rollout_result.actions[step]).shape[1])
            if step < len(rollout_result.actions)
            else 1
        )
        robot_info["vlm_trace"] = {
            "enabled": True,
            "episode_id": episode_id,
            "robot_id": "env_0",
            "sample_hz": fps,
            "chunk": {
                "timestamp_start_sec": step / fps,
                "timestamp_end_sec": (step + 1) / fps,
                "executed_count": executed_count,
            },
        }


class RolloutDatasetWriter:
    def __init__(
        self,
        root: str | Path,
        *,
        rank: int = 0,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        self.root = Path(root).resolve()
        self._rank = int(rank)
        self._episodes_dir = self.root / "episodes"
        self._episodes_dir.mkdir(parents=True, exist_ok=True)
        self._manifest_path = self.root / "dataset.json"
        self._dataset_id = self._load_or_create_manifest(metadata or {})
        prefix = f"rank{self._rank:03d}-episode"
        existing = [path for path in self._episodes_dir.iterdir() if path.name.startswith(prefix)]
        self._next_episode_index = (
            max(int(path.name.removeprefix(prefix)) for path in existing) + 1
            if existing
            else 0
        )

    @property
    def dataset_id(self) -> str:
        return self._dataset_id

    def _load_or_create_manifest(self, metadata: dict[str, Any]) -> str:
        if self._manifest_path.exists():
            manifest = json.loads(self._manifest_path.read_text(encoding="utf-8"))
            if int(manifest.get("format_version", -1)) != FORMAT_VERSION:
                raise ValueError(
                    f"Unsupported rollout dataset format at {self.root}: "
                    f"{manifest.get('format_version')}"
                )
            return str(manifest["dataset_id"])

        dataset_id = str(uuid.uuid4())
        _atomic_write_json(
            self._manifest_path,
            {
                "format_version": FORMAT_VERSION,
                "dataset_id": dataset_id,
                **metadata,
            },
        )
        return dataset_id

    def save_episode(
        self,
        rollout_result: RolloutResult,
        rollout_info: dict[str, Any],
        *,
        metadata: dict[str, Any] | None = None,
    ) -> RolloutEpisode:
        if _num_envs(rollout_result) != 1:
            raise ValueError("Rollout dataset archiving currently requires one env per rank.")

        episode_id = f"rank{self._rank:03d}-episode{self._next_episode_index:06d}"
        final_dir = self._episodes_dir / episode_id
        if final_dir.exists():
            raise FileExistsError(f"Episode already exists: {final_dir}")

        tmp_dir = Path(tempfile.mkdtemp(dir=self._episodes_dir, prefix=f".{episode_id}-"))
        sanitized = copy.deepcopy(rollout_result)
        try:
            video_metadata = _encode_episode_video(
                sanitized,
                tmp_dir / _ROLLOUT_VIDEO_FILENAME,
                tmp_dir / _ROLLOUT_VIDEO_FRAMES_FILENAME,
            )
            video_path = (
                tmp_dir / str(video_metadata["path"])
                if video_metadata.get("path") is not None
                else None
            )
            _ensure_vlm_traces(
                sanitized,
                episode_id=episode_id,
                fps=float(video_metadata.get("fps") or 2.0),
            )
            _sanitize_vlm_traces(
                sanitized,
                video_path=video_path,
                time_origin_sec=float(video_metadata.get("time_origin_sec", 0.0)),
                video_metadata=video_metadata,
            )
            torch.save(
                {
                    "format_version": FORMAT_VERSION,
                    "dataset_id": self._dataset_id,
                    "episode_id": episode_id,
                    "rollout_result": _rollout_to_dict(sanitized),
                    "rollout_info": copy.deepcopy(rollout_info),
                },
                tmp_dir / "rollout.pt",
            )
            episode_metadata = {
                "format_version": FORMAT_VERSION,
                "dataset_id": self._dataset_id,
                "episode_id": episode_id,
                "num_chunk_steps": len(sanitized.rewards),
                "task_description": _task_description(sanitized),
                "video": video_metadata,
                **(metadata or {}),
            }
            _atomic_write_json(tmp_dir / "episode.json", episode_metadata)
            os.replace(tmp_dir, final_dir)
        except BaseException:
            shutil.rmtree(tmp_dir, ignore_errors=True)
            raise

        self._next_episode_index += 1
        return load_rollout_episode(final_dir)


def load_rollout_episode(episode_dir: str | Path) -> RolloutEpisode:
    episode_dir = Path(episode_dir).resolve()
    payload = torch.load(episode_dir / "rollout.pt", map_location="cpu", weights_only=False)
    if int(payload.get("format_version", -1)) != FORMAT_VERSION:
        raise ValueError(f"Unsupported rollout episode format: {episode_dir}")
    metadata_path = episode_dir / "episode.json"
    metadata = (
        json.loads(metadata_path.read_text(encoding="utf-8"))
        if metadata_path.exists()
        else {}
    )
    rollout_result = _rollout_from_dict(payload["rollout_result"])
    video_path = episode_dir / _ROLLOUT_VIDEO_FILENAME
    if video_path.is_file():
        _sanitize_vlm_traces(rollout_result, video_path=video_path, time_origin_sec=0.0)
    return RolloutEpisode(
        rollout_result=rollout_result,
        rollout_info=payload.get("rollout_info", {}),
        dataset_id=str(payload["dataset_id"]),
        episode_id=str(payload["episode_id"]),
        dataset_path=str(episode_dir.parent.parent),
        metadata=metadata,
    )


def iter_rollout_episodes(
    dataset_paths: list[str] | tuple[str, ...],
    *,
    rank: int = 0,
    world_size: int = 1,
) -> Iterator[RolloutEpisode]:
    episode_index = 0
    for dataset_path in dataset_paths:
        root = Path(dataset_path).resolve()
        manifest_path = root / "dataset.json"
        if not manifest_path.exists():
            raise FileNotFoundError(f"Rollout dataset manifest not found: {manifest_path}")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if int(manifest.get("format_version", -1)) != FORMAT_VERSION:
            raise ValueError(f"Unsupported rollout dataset format: {root}")
        for episode_dir in sorted((root / "episodes").iterdir()):
            if not episode_dir.is_dir() or episode_dir.name.startswith("."):
                continue
            if episode_index % world_size == rank:
                yield load_rollout_episode(episode_dir)
            episode_index += 1

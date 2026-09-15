from __future__ import annotations

import json
import logging
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

from vlarlkit.utils.video_annotation import load_annotation_font, wrap_text

LOGGER = logging.getLogger(__name__)


def _read_jsonl_first_row(path: str | Path) -> dict[str, Any]:
    path = Path(path)
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                row = json.loads(line)
                if not isinstance(row, dict):
                    raise ValueError(f"Expected JSONL row to be a dict, got {type(row).__name__}")
                return row
    raise ValueError(f"No JSON rows found in {path}")


def _is_local_server_url(server_url: str) -> bool:
    hostname = urllib.parse.urlparse(server_url).hostname
    return hostname in {"127.0.0.1", "localhost", "::1"}


def _safe_path_component(value: Any) -> str:
    text = str(value)
    cleaned = "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in text)
    return cleaned.strip("_") or "unknown"


def parse_progress_response(response: dict[str, Any]) -> tuple[list[float], list[float]]:
    if "output_jsonl" in response:
        response = _read_jsonl_first_row(response["output_jsonl"])
    elif "jsonl_path" in response:
        response = _read_jsonl_first_row(response["jsonl_path"])

    times = response.get("pred_curve_point_times_sec")
    progress = response.get("pred_curve_point_progress")
    if times is None or progress is None:
        raise ValueError(
            "VLM response must contain pred_curve_point_times_sec and "
            "pred_curve_point_progress, or an output_jsonl/jsonl_path."
        )

    times = [float(x) for x in times]
    progress = [float(x) for x in progress]
    if len(times) != len(progress):
        raise ValueError(
            "Progress response has mismatched keypoint lengths: "
            f"{len(times)} times vs {len(progress)} progress values."
        )
    if not times:
        raise ValueError("Progress response contains no keypoints.")
    return times, progress


def interpolate_progress(
    keypoint_times: list[float],
    keypoint_progress: list[float],
    query_times: np.ndarray,
) -> np.ndarray:
    times = np.asarray(keypoint_times, dtype=np.float32).reshape(-1)
    progress = np.asarray(keypoint_progress, dtype=np.float32).reshape(-1)
    if times.shape != progress.shape:
        raise ValueError(f"Mismatched progress curve shapes: {times.shape} and {progress.shape}")
    if times.size == 0:
        raise ValueError("Cannot interpolate an empty progress curve.")

    order = np.argsort(times)
    times = times[order]
    progress = progress[order]
    unique_times, inverse = np.unique(times, return_inverse=True)
    if unique_times.shape[0] != times.shape[0]:
        deduplicated = np.empty_like(unique_times, dtype=np.float32)
        for dst_idx, timestamp in enumerate(unique_times):
            values = progress[inverse == dst_idx]
            if not np.allclose(values, values[0], atol=1e-6, rtol=0.0):
                raise ValueError(
                    "Conflicting VLAC progress values at the same timestamp: "
                    f"time={float(timestamp):.6f}s, values={values.tolist()}."
                )
            deduplicated[dst_idx] = values[0]
        times = unique_times
        progress = deduplicated

    return np.interp(
        query_times.astype(np.float32),
        times.astype(np.float32),
        progress.astype(np.float32),
        left=float(progress[0]),
        right=float(progress[-1]),
    ).astype(np.float32)


def compute_potential_rewards(
    chunk_start_times: list[float],
    chunk_end_times: list[float],
    keypoint_times: list[float],
    keypoint_progress: list[float],
    *,
    beta: float = 1.0,
    gamma_chunk: float = 0.99,
    progress_scale: float = 0.01,
) -> np.ndarray:
    starts = np.asarray(chunk_start_times, dtype=np.float32).reshape(-1)
    ends = np.asarray(chunk_end_times, dtype=np.float32).reshape(-1)
    if starts.shape != ends.shape:
        raise ValueError(f"Mismatched chunk boundary shapes: {starts.shape} and {ends.shape}")

    phi_start = interpolate_progress(keypoint_times, keypoint_progress, starts) * float(progress_scale)
    phi_end = interpolate_progress(keypoint_times, keypoint_progress, ends) * float(progress_scale)
    rewards = float(beta) * (float(gamma_chunk) * phi_end - phi_start)
    return rewards.astype(np.float32)


def compute_progress_minus_one_rewards(
    chunk_end_times: list[float],
    keypoint_times: list[float],
    keypoint_progress: list[float],
    *,
    beta: float = 1.0,
) -> np.ndarray:
    ends = np.asarray(chunk_end_times, dtype=np.float32).reshape(-1)
    progress_end = interpolate_progress(keypoint_times, keypoint_progress, ends)
    rewards = float(beta) * (progress_end / 100.0 - 1.0)
    return rewards.astype(np.float32)


class VLMProgressRewardClient:
    def __init__(
        self,
        *,
        server_url: str | None = None,
        timeout_sec: float = 1800.0,
        mock_jsonl_path: str | None = None,
    ) -> None:
        self._server_url = server_url.rstrip("/") if server_url else None
        self._timeout_sec = float(timeout_sec)
        self._mock_jsonl_path = mock_jsonl_path

    def score_episode(self, payload: dict[str, Any]) -> dict[str, Any]:
        if self._mock_jsonl_path:
            return _read_jsonl_first_row(self._mock_jsonl_path)
        if not self._server_url:
            raise RuntimeError(
                "VLM reward_source requires algorithm.vlm_reward.server_url "
                "or algorithm.vlm_reward.mock_jsonl_path."
            )

        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        request = urllib.request.Request(
            f"{self._server_url}/score_episode",
            data=data,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        if _is_local_server_url(self._server_url):
            opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
            response_ctx = opener.open(request, timeout=self._timeout_sec)
        else:
            response_ctx = urllib.request.urlopen(request, timeout=self._timeout_sec)
        with response_ctx as response:
            body = response.read().decode("utf-8")
        result = json.loads(body)
        if not isinstance(result, dict):
            raise ValueError(f"VLM reward service returned {type(result).__name__}, expected dict.")
        if result.get("ok") is False:
            raise RuntimeError(str(result.get("error", "VLM reward service failed")))
        return result.get("result", result)


@dataclass
class _ChunkTrace:
    rollout_step: int
    env_id: int
    t_start: float
    t_end: float
    executed_count: int
    original_t_start: float | None = None
    original_t_end: float | None = None


@dataclass
class _EpisodeTrace:
    env_id: int
    episode_id: str
    robot_id: str
    manifest_path: str | None = None
    video_path: str | None = None
    task_instruction: str | None = None
    sample_hz: float | None = None
    chunks: list[_ChunkTrace] = field(default_factory=list)
    frame_payloads: list[dict[str, Any]] = field(default_factory=list)
    frame_source: str | None = None
    frame_count: int = 0
    time_origin_sec: float = 0.0
    original_manifest_path: str | None = None


def _rounded_time(value: float) -> float:
    return round(float(value), 6)


def _shift_time(value: float, origin: float) -> float:
    return _rounded_time(max(0.0, float(value) - float(origin)))


def _chunk_raw_start(chunk: _ChunkTrace) -> float:
    return float(chunk.original_t_start if chunk.original_t_start is not None else chunk.t_start)


def _chunk_raw_end(chunk: _ChunkTrace) -> float:
    return float(chunk.original_t_end if chunk.original_t_end is not None else chunk.t_end)


def _time_origin_from_frames(
    frames: list[dict[str, Any]],
    chunks: list[_ChunkTrace],
) -> float:
    for frame in frames:
        if "timestamp_sec" in frame:
            return float(frame["timestamp_sec"])
    if chunks:
        return _chunk_raw_start(chunks[0])
    return 0.0


def _normalize_chunk(chunk: _ChunkTrace, time_origin_sec: float) -> _ChunkTrace:
    original_start = _chunk_raw_start(chunk)
    original_end = _chunk_raw_end(chunk)
    normalized_start = _shift_time(original_start, time_origin_sec)
    normalized_end = _shift_time(original_end, time_origin_sec)
    if normalized_end < normalized_start:
        normalized_end = normalized_start
    return _ChunkTrace(
        rollout_step=chunk.rollout_step,
        env_id=chunk.env_id,
        t_start=normalized_start,
        t_end=normalized_end,
        executed_count=chunk.executed_count,
        original_t_start=original_start,
        original_t_end=original_end,
    )


def _apply_episode_timebase(
    episode: _EpisodeTrace,
    *,
    time_origin_sec: float,
    frame_source: str | None,
    frame_count: int,
) -> None:
    episode.time_origin_sec = _rounded_time(time_origin_sec)
    episode.frame_source = frame_source or episode.frame_source
    episode.frame_count = int(frame_count)
    episode.chunks = [_normalize_chunk(chunk, time_origin_sec) for chunk in episode.chunks]


def _chunk_record(chunk: _ChunkTrace, *, reward: float | None = None) -> dict[str, Any]:
    record: dict[str, Any] = {
        "rollout_step": chunk.rollout_step,
        "env_id": chunk.env_id,
        "timestamp_start_sec": chunk.t_start,
        "timestamp_end_sec": chunk.t_end,
        "executed_count": chunk.executed_count,
    }
    if chunk.original_t_start is not None:
        record["original_timestamp_start_sec"] = _rounded_time(chunk.original_t_start)
    if chunk.original_t_end is not None:
        record["original_timestamp_end_sec"] = _rounded_time(chunk.original_t_end)
    if reward is not None:
        record["reward"] = float(reward)
    return record


def _validate_vlm_input_timebase(
    episode: _EpisodeTrace,
    response: dict[str, Any],
) -> None:
    if not episode.chunks:
        return
    input_times = response.get("input_timestamps_sec")
    if not isinstance(input_times, list) or not input_times:
        return

    input_end = max(float(timestamp) for timestamp in input_times)
    chunk_end = max(chunk.t_end for chunk in episode.chunks)
    sample_hz = float(
        response.get("input_sample_hz")
        or episode.sample_hz
        or 2.0
    )
    tolerance_sec = 1.0 / max(sample_hz, 0.1) + 1e-6
    alignment_error_sec = input_end - chunk_end
    response["vlarlkit_timebase_alignment_error_sec"] = _rounded_time(
        alignment_error_sec
    )
    if abs(alignment_error_sec) > tolerance_sec:
        raise RuntimeError(
            "Reward video and action chunks use different episode timebases: "
            f"video_end={input_end:.3f}s, chunk_end={chunk_end:.3f}s, "
            f"error={alignment_error_sec:+.3f}s, tolerance={tolerance_sec:.3f}s. "
            "Refusing to store misaligned rewards."
        )


def _normalize_frame_records(
    frames: list[dict[str, Any]],
    *,
    time_origin_sec: float,
) -> list[dict[str, Any]]:
    normalized_frames: list[dict[str, Any]] = []
    for fallback_idx, frame in enumerate(frames):
        original_timestamp = float(frame.get("original_timestamp_sec", frame.get("timestamp_sec", fallback_idx)))
        normalized = dict(frame)
        normalized["timestamp_sec"] = _shift_time(original_timestamp, time_origin_sec)
        normalized["original_timestamp_sec"] = _rounded_time(original_timestamp)
        normalized_frames.append(normalized)
    return normalized_frames


def _load_manifest_frames(manifest_path: str | None) -> list[dict[str, Any]]:
    if not manifest_path:
        return []
    manifest_path_obj = Path(manifest_path)
    manifest = json.loads(manifest_path_obj.read_text(encoding="utf-8"))
    frames = manifest.get("frames", [])
    if not isinstance(frames, list):
        return []
    resolved_frames = []
    for frame in frames:
        if not isinstance(frame, dict) or not frame.get("path"):
            continue
        row = dict(frame)
        frame_path = Path(str(row["path"]))
        if not frame_path.is_absolute():
            frame_path = manifest_path_obj.parent / frame_path
        row["path"] = str(frame_path.resolve())
        resolved_frames.append(row)
    return resolved_frames


def _load_video_frames_from_response(
    video_path: str | None,
    response: dict[str, Any],
) -> list[dict[str, Any]]:
    if not video_path:
        return []
    indices = response.get("input_frame_indices") or []
    timestamps = response.get("input_timestamps_sec") or []

    import imageio.v2 as imageio

    frames: list[dict[str, Any]] = []
    reader = imageio.get_reader(str(video_path))
    try:
        if indices:
            for idx, frame_index in enumerate(indices):
                image = reader.get_data(int(frame_index))
                timestamp = float(timestamps[idx]) if idx < len(timestamps) else float(idx)
                frames.append(
                    {
                        "image": Image.fromarray(
                            np.asarray(image).astype(np.uint8)
                        ).convert("RGB"),
                        "timestamp_sec": timestamp,
                        "frame_index": int(frame_index),
                    }
                )
        else:
            video_path_obj = Path(video_path)
            timestamp_rows = []
            timestamp_path = video_path_obj.with_name(
                f"{video_path_obj.stem}_frames.json"
            )
            if timestamp_path.exists():
                timestamp_record = json.loads(timestamp_path.read_text(encoding="utf-8"))
                timestamp_rows = timestamp_record.get("frames", [])
            fps = float(reader.get_meta_data().get("fps", 2.0) or 2.0)
            for frame_index, image in enumerate(reader):
                timestamp = (
                    float(timestamp_rows[frame_index]["timestamp_sec"])
                    if frame_index < len(timestamp_rows)
                    else frame_index / fps
                )
                frames.append(
                    {
                        "image": Image.fromarray(
                            np.asarray(image).astype(np.uint8)
                        ).convert("RGB"),
                        "timestamp_sec": timestamp,
                        "frame_index": frame_index,
                    }
                )
    finally:
        reader.close()
    return frames


def _load_render_frames(episode: _EpisodeTrace, response: dict[str, Any]) -> list[dict[str, Any]]:
    frame_rows = _load_manifest_frames(episode.manifest_path)
    frames: list[dict[str, Any]] = []
    for frame in frame_rows:
        frame_path = Path(str(frame["path"])).resolve()
        if not frame_path.exists():
            continue
        frames.append(
            {
                "image": Image.open(frame_path).convert("RGB"),
                "timestamp_sec": float(frame.get("timestamp_sec", len(frames))),
                "frame_index": int(frame.get("frame_index", len(frames))),
                "path": str(frame_path),
            }
        )
    if frames:
        return frames
    return _load_video_frames_from_response(episode.video_path, response)


def _write_manifest(
    *,
    manifest_path: Path,
    episode: _EpisodeTrace,
    frames: list[dict[str, Any]],
    frame_source: str,
    time_origin_sec: float,
    original_manifest_path: str | None = None,
) -> None:
    manifest = {
        "version": 1,
        "complete": True,
        "episode_id": episode.episode_id,
        "robot_id": episode.robot_id,
        "instruction": episode.task_instruction,
        "sample_hz": episode.sample_hz,
        "frame_source": frame_source,
        "timestamp_timebase": "episode_local_sec",
        "time_origin_sec": _rounded_time(time_origin_sec),
        "original_manifest_path": original_manifest_path,
        "frames": frames,
        "chunks": [_chunk_record(chunk) for chunk in episode.chunks],
    }
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")


def _normalize_readable_manifest(
    episode: _EpisodeTrace,
    *,
    frame_output_dir: str | Path | None,
) -> None:
    if not episode.manifest_path:
        return
    manifest_path = Path(str(episode.manifest_path))
    if not manifest_path.exists():
        return

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    frame_rows = _load_manifest_frames(str(manifest_path))
    frame_rows.sort(key=lambda frame: (float(frame.get("timestamp_sec", 0.0)), int(frame.get("frame_index", 0))))
    frame_source = str(manifest.get("frame_source") or "manifest")
    time_origin_sec = _time_origin_from_frames(frame_rows, episode.chunks)
    _apply_episode_timebase(
        episode,
        time_origin_sec=time_origin_sec,
        frame_source=frame_source,
        frame_count=len(frame_rows),
    )
    if not frame_rows:
        return

    if abs(time_origin_sec) <= 1e-6:
        return
    if frame_output_dir is None:
        raise RuntimeError(
            "VLM trace manifest starts at a non-zero timestamp, but no frame_output_dir "
            "or render_output_dir was provided for a local-time manifest copy."
        )

    episode_dir = (
        Path(frame_output_dir)
        / f"{_safe_path_component(episode.robot_id)}_episode_{_safe_path_component(episode.episode_id)}_manifest_timebase"
    )
    episode_dir.mkdir(parents=True, exist_ok=True)
    local_manifest_path = episode_dir / "manifest.json"
    normalized_frames = _normalize_frame_records(frame_rows, time_origin_sec=time_origin_sec)
    _write_manifest(
        manifest_path=local_manifest_path,
        episode=episode,
        frames=normalized_frames,
        frame_source=frame_source,
        time_origin_sec=time_origin_sec,
        original_manifest_path=str(manifest_path.resolve()),
    )
    episode.original_manifest_path = str(manifest_path.resolve())
    episode.manifest_path = str(local_manifest_path.resolve())


def _image_array_to_pil(image: Any) -> Image.Image:
    arr = np.asarray(image)
    if arr.ndim == 4:
        arr = arr[0]
    if arr.ndim != 3:
        raise ValueError(f"Expected image with shape [H,W,C], got {arr.shape}")
    if arr.shape[0] in (1, 3) and arr.shape[-1] not in (1, 3):
        arr = np.moveaxis(arr, 0, -1)
    if np.issubdtype(arr.dtype, np.floating):
        if float(np.nanmax(arr)) <= 1.0:
            arr = arr * 255.0
        arr = np.clip(arr, 0, 255).astype(np.uint8)
    elif arr.dtype != np.uint8:
        arr = np.clip(arr, 0, 255).astype(np.uint8)
    if arr.shape[-1] == 1:
        arr = np.repeat(arr, 3, axis=-1)
    return Image.fromarray(arr[..., :3]).convert("RGB")


def _extract_main_image(obs: dict[str, Any], env_id: int) -> Image.Image:
    if "main_images" in obs and obs["main_images"] is not None:
        images = np.asarray(obs["main_images"])
        return _image_array_to_pil(images[env_id])
    camera_images = obs.get("camera_images")
    if isinstance(camera_images, dict) and "front" in camera_images:
        images = np.asarray(camera_images["front"])
        return _image_array_to_pil(images[env_id])
    raise ValueError("Rollout observation does not contain main_images or camera_images['front'].")


def _write_pil_jpeg(path: Path, image: Image.Image) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    image.convert("RGB").save(path, quality=95)


def _materialize_trace_frames(
    episode: _EpisodeTrace,
    *,
    frame_output_dir: str | Path,
) -> str | None:
    if not episode.frame_payloads:
        return None

    episode_dir = (
        Path(frame_output_dir)
        / f"{_safe_path_component(episode.robot_id)}_episode_{_safe_path_component(episode.episode_id)}"
    )
    frames_dir = episode_dir / "frames"
    frames_dir.mkdir(parents=True, exist_ok=True)

    frames = []
    seen_indices = set()
    for fallback_idx, payload in enumerate(episode.frame_payloads):
        frame_index = int(payload.get("frame_index", fallback_idx))
        if frame_index in seen_indices:
            continue
        jpeg_bytes = payload.get("jpeg_bytes")
        if isinstance(jpeg_bytes, str):
            jpeg_bytes = jpeg_bytes.encode("latin1")
        if not isinstance(jpeg_bytes, (bytes, bytearray)):
            continue
        seen_indices.add(frame_index)
        frame_path = frames_dir / f"frame_{frame_index:06d}.jpg"
        frame_path.write_bytes(bytes(jpeg_bytes))
        frames.append(
            {
                "frame_index": frame_index,
                "timestamp_sec": float(payload.get("timestamp_sec", len(frames))),
                "camera": payload.get("camera"),
                "path": str(frame_path.resolve()),
                "source_path": payload.get("source_path"),
            }
        )

    if not frames:
        return None
    frames.sort(key=lambda frame: (float(frame["timestamp_sec"]), int(frame["frame_index"])))
    time_origin_sec = _time_origin_from_frames(frames, episode.chunks)
    _apply_episode_timebase(
        episode,
        time_origin_sec=time_origin_sec,
        frame_source="robot_trace_transfer",
        frame_count=len(frames),
    )
    frames = _normalize_frame_records(frames, time_origin_sec=time_origin_sec)
    manifest_path = episode_dir / "manifest.json"
    _write_manifest(
        manifest_path=manifest_path,
        episode=episode,
        frames=frames,
        frame_source="robot_trace_transfer",
        time_origin_sec=time_origin_sec,
        original_manifest_path=episode.manifest_path,
    )
    episode.original_manifest_path = episode.manifest_path
    return str(manifest_path.resolve())


def _materialize_rollout_obs_frames(
    episode: _EpisodeTrace,
    rollout_result: Any,
    *,
    frame_output_dir: str | Path,
) -> str | None:
    if not episode.chunks:
        return None

    episode_dir = (
        Path(frame_output_dir)
        / f"{_safe_path_component(episode.robot_id)}_episode_{_safe_path_component(episode.episode_id)}_rollout_obs"
    )
    frames_dir = episode_dir / "frames"
    frames_dir.mkdir(parents=True, exist_ok=True)

    frame_specs: list[tuple[float, Image.Image, str]] = []
    first_chunk = episode.chunks[0]
    frame_specs.append(
        (
            first_chunk.t_start,
            _extract_main_image(rollout_result.obs[first_chunk.rollout_step], episode.env_id),
            f"obs_step_{first_chunk.rollout_step}",
        )
    )
    for chunk in episode.chunks:
        frame_specs.append(
            (
                chunk.t_end,
                _extract_main_image(rollout_result.next_obs[chunk.rollout_step], episode.env_id),
                f"next_obs_step_{chunk.rollout_step}",
            )
        )

    frames = []
    seen_times: set[float] = set()
    for frame_index, (timestamp_sec, image, source) in enumerate(frame_specs):
        rounded_time = round(float(timestamp_sec), 6)
        if rounded_time in seen_times:
            continue
        seen_times.add(rounded_time)
        frame_path = frames_dir / f"frame_{frame_index:06d}.jpg"
        _write_pil_jpeg(frame_path, image)
        frames.append(
            {
                "frame_index": len(frames),
                "timestamp_sec": rounded_time,
                "camera": "main_image",
                "path": str(frame_path.resolve()),
                "source": source,
            }
        )

    if not frames:
        return None
    time_origin_sec = _time_origin_from_frames(frames, episode.chunks)
    _apply_episode_timebase(
        episode,
        time_origin_sec=time_origin_sec,
        frame_source="rollout_obs_fallback",
        frame_count=len(frames),
    )
    frames = _normalize_frame_records(frames, time_origin_sec=time_origin_sec)
    manifest_path = episode_dir / "manifest.json"
    _write_manifest(
        manifest_path=manifest_path,
        episode=episode,
        frames=frames,
        frame_source="rollout_obs_fallback",
        time_origin_sec=time_origin_sec,
        original_manifest_path=episode.manifest_path,
    )
    LOGGER.warning(
        "Using rollout observation fallback for VLM reward video: episode=%s robot=%s "
        "frames=%d chunks=%d. This is chunk-boundary imagery, not true 2 Hz robot video.",
        episode.episode_id,
        episode.robot_id,
        len(frames),
        len(episode.chunks),
    )
    return str(manifest_path.resolve())


def _fit_image(image: Image.Image, size: tuple[int, int]) -> Image.Image:
    target_w, target_h = size
    image = image.convert("RGB")
    scale = min(target_w / image.width, target_h / image.height)
    width = max(1, int(image.width * scale))
    height = max(1, int(image.height * scale))
    return image.resize((width, height), Image.Resampling.BILINEAR)


def _interp_scalar(times: list[float], values: list[float], query: float) -> float:
    if not times:
        return 0.0
    arr = interpolate_progress(times, values, np.asarray([query], dtype=np.float32))
    return float(arr[0])


def _transition_at_time(
    episode: _EpisodeTrace,
    timestamp_sec: float,
) -> tuple[int, str]:
    if not episode.chunks:
        return -1, "unavailable"
    if timestamp_sec < episode.chunks[0].t_start:
        return 0, "episode start"

    current_idx = 0
    for idx, chunk in enumerate(episode.chunks):
        if chunk.t_start > timestamp_sec:
            break
        current_idx = idx

    chunk = episode.chunks[current_idx]
    if timestamp_sec <= chunk.t_end:
        return current_idx, "action execution"
    if current_idx + 1 < len(episode.chunks):
        return current_idx, "policy inference"
    return current_idx, "episode complete"


def _draw_polyline(
    draw: ImageDraw.ImageDraw,
    points: list[tuple[float, float]],
    *,
    fill: tuple[int, int, int],
    width: int = 2,
) -> None:
    if len(points) >= 2:
        draw.line(points, fill=fill, width=width, joint="curve")
    elif points:
        x, y = points[0]
        draw.ellipse((x - 2, y - 2, x + 2, y + 2), fill=fill)


def _render_reward_frame(
    frame: Image.Image,
    *,
    timestamp_sec: float,
    episode: _EpisodeTrace,
    keypoint_times: list[float],
    keypoint_progress: list[float],
    rewards: np.ndarray,
    duration_sec: float,
) -> Image.Image:
    canvas = Image.new("RGB", (1280, 720), (20, 22, 26))
    draw = ImageDraw.Draw(canvas)
    title_font = load_annotation_font(22)
    task_font = load_annotation_font(17)
    body_font = load_annotation_font(16)
    small_font = load_annotation_font(14)

    video_box = (24, 24, 784, 594)
    fitted = _fit_image(frame, (video_box[2] - video_box[0], video_box[3] - video_box[1]))
    paste_x = video_box[0] + ((video_box[2] - video_box[0]) - fitted.width) // 2
    paste_y = video_box[1] + ((video_box[3] - video_box[1]) - fitted.height) // 2
    canvas.paste(fitted, (paste_x, paste_y))
    draw.rectangle(video_box, outline=(86, 92, 104), width=2)

    current_chunk_idx, phase = _transition_at_time(episode, timestamp_sec)

    progress_now = _interp_scalar(keypoint_times, keypoint_progress, timestamp_sec)
    reward_now = float(rewards[current_chunk_idx]) if current_chunk_idx >= 0 else 0.0
    draw.text(
        (24, 606),
        f"episode={episode.episode_id} robot={episode.robot_id}",
        font=body_font,
        fill=(236, 238, 242),
    )
    draw.text(
        (24, 634),
        f"t={timestamp_sec:.2f}s progress={progress_now:.1f}% "
        f"reward={reward_now:+.4f}",
        font=body_font,
        fill=(236, 238, 242),
    )
    transition_index = current_chunk_idx + 1 if current_chunk_idx >= 0 else 0
    draw.text(
        (24, 662),
        f"transition={transition_index}/{len(episode.chunks)}",
        font=body_font,
        fill=(236, 238, 242),
    )
    if episode.frame_source:
        draw.text(
            (24, 690),
            f"frames={episode.frame_source} source_count={episode.frame_count}",
            font=small_font,
            fill=(180, 186, 196),
        )

    panel_x = 820
    draw.text(
        (panel_x, 24),
        "VLM Progress And Transition Rewards",
        font=title_font,
        fill=(236, 238, 242),
    )
    task = episode.task_instruction.strip() if episode.task_instruction else "unavailable"
    task_lines = wrap_text(
        draw,
        f"Task: {task}",
        font=task_font,
        max_width=420,
        max_lines=3,
    )
    for line_index, line in enumerate(task_lines):
        draw.text(
            (panel_x, 58 + line_index * 21),
            line,
            font=task_font,
            fill=(236, 238, 242),
        )

    plot_left = 865
    plot_right = 1240
    graph = (plot_left, 148, plot_right, 335)
    draw.rectangle(graph, outline=(86, 92, 104), width=1)
    for frac in (0.25, 0.5, 0.75):
        x = graph[0] + frac * (graph[2] - graph[0])
        draw.line((x, graph[1], x, graph[3]), fill=(50, 54, 62))
    draw.text(
        (panel_x, graph[1] - 22),
        "progress (%)",
        font=small_font,
        fill=(180, 186, 196),
    )
    draw.text(
        (graph[0], graph[3] + 4),
        "0s",
        font=small_font,
        fill=(180, 186, 196),
    )
    draw.text(
        (graph[2] - 58, graph[3] + 4),
        f"{duration_sec:.1f}s",
        font=small_font,
        fill=(180, 186, 196),
    )

    def x_map(t: float) -> float:
        fraction = max(0.0, min(t, duration_sec)) / max(duration_sec, 1e-6)
        return graph[0] + fraction * (graph[2] - graph[0])

    def y_map(p: float) -> float:
        clipped = max(-100.0, min(float(p), 100.0))
        fraction = (clipped + 100.0) / 200.0
        return graph[3] - fraction * (graph[3] - graph[1])

    for tick in (-100, -50, 0, 50, 100):
        y = y_map(tick)
        color = (86, 92, 104) if tick == 0 else (50, 54, 62)
        draw.line((graph[0], y, graph[2], y), fill=color, width=1)
        draw.text(
            (graph[0] - 8, y),
            f"{tick}%",
            font=small_font,
            fill=(180, 186, 196),
            anchor="rm",
        )

    progress_points = [
        (x_map(t), y_map(p))
        for t, p in zip(keypoint_times, keypoint_progress)
    ]
    _draw_polyline(draw, progress_points, fill=(95, 166, 255), width=3)
    for x, y in progress_points:
        draw.ellipse((x - 4, y - 4, x + 4, y + 4), fill=(95, 166, 255))
    current_x = x_map(timestamp_sec)
    draw.line((current_x, graph[1], current_x, graph[3]), fill=(255, 210, 94), width=2)

    reward_box = (plot_left, 400, plot_right, 555)
    draw.rectangle(reward_box, outline=(86, 92, 104), width=1)
    draw.text(
        (panel_x, reward_box[1] - 24),
        "transition reward",
        font=small_font,
        fill=(180, 186, 196),
    )
    zero_y = (reward_box[1] + reward_box[3]) / 2
    draw.line((reward_box[0], zero_y, reward_box[2], zero_y), fill=(86, 92, 104), width=1)
    observed_max_abs_reward = (
        float(np.max(np.abs(rewards))) if rewards.size else 0.0
    )
    max_abs_reward = max(observed_max_abs_reward, 1e-6)
    reward_half_height = (reward_box[3] - reward_box[1]) * 0.42

    if observed_max_abs_reward <= 1e-12:
        reward_ticks = (0.0,)
    else:
        reward_ticks = (
            -max_abs_reward,
            -max_abs_reward / 2.0,
            0.0,
            max_abs_reward / 2.0,
            max_abs_reward,
        )
    for tick in reward_ticks:
        y = zero_y - (tick / max_abs_reward) * reward_half_height
        color = (86, 92, 104) if abs(tick) <= 1e-12 else (50, 54, 62)
        draw.line((reward_box[0], y, reward_box[2], y), fill=color, width=1)
        label = "0.00" if abs(tick) <= 1e-12 else f"{tick:+.2f}"
        draw.text(
            (reward_box[0] - 8, y),
            label,
            font=small_font,
            fill=(180, 186, 196),
            anchor="rm",
        )

    for idx, (chunk, reward) in enumerate(zip(episode.chunks, rewards, strict=True)):
        x0 = x_map(chunk.t_start)
        x1 = x_map(chunk.t_end)
        x0 = max(reward_box[0], min(reward_box[2], x0))
        x1 = max(reward_box[0], min(reward_box[2], x1))
        if x1 <= x0:
            x1 = min(reward_box[2], x0 + 2)
        bar_h = (float(reward) / max_abs_reward) * reward_half_height
        y0 = zero_y - bar_h
        color = (74, 188, 118) if reward >= 0 else (226, 92, 92)
        draw.rectangle((x0, min(zero_y, y0), x1, max(zero_y, y0)), fill=color)
        if idx == current_chunk_idx:
            draw.rectangle(
                (x0, reward_box[1], x1, reward_box[3]),
                outline=(255, 210, 94),
                width=2,
            )

    if current_chunk_idx >= 0:
        chunk = episode.chunks[current_chunk_idx]
        details = [
            f"rollout_step: {chunk.rollout_step}",
            f"chunk time: {chunk.t_start:.2f}s - {chunk.t_end:.2f}s",
            f"executed actions: {chunk.executed_count}",
            f"reward: {reward_now:+.6f}",
            f"phase: {phase}",
        ]
    else:
        details = [
            "rollout_step: unavailable",
            "chunk time: unavailable",
            "executed actions: unavailable",
            "reward: +0.000000",
            f"phase: {phase}",
        ]
    for line_idx, text in enumerate(details):
        draw.text((panel_x, 578 + line_idx * 31), text, font=body_font, fill=(236, 238, 242))

    return canvas


def _select_frame_at_time(frames: list[dict[str, Any]], timestamp_sec: float) -> dict[str, Any]:
    frame_times = np.asarray([float(frame["timestamp_sec"]) for frame in frames], dtype=np.float32)
    idx = int(np.argmin(np.abs(frame_times - float(timestamp_sec))))
    return frames[idx]


def _render_timestamps(duration_sec: float, fps: float, render_max_frames: int) -> list[float]:
    if duration_sec <= 1e-6:
        timestamps = [0.0]
    else:
        frame_count = max(1, int(np.ceil(duration_sec * fps)) + 1)
        timestamps = [_rounded_time(idx / fps) for idx in range(frame_count)]
        if timestamps[-1] < duration_sec - 1e-6:
            timestamps.append(_rounded_time(duration_sec))
    if render_max_frames > 0:
        timestamps = timestamps[:render_max_frames]
    return timestamps


def _write_reward_artifacts(
    *,
    episode: _EpisodeTrace,
    task_instruction: str | None,
    response: dict[str, Any],
    reward_mode: str,
    keypoint_times: list[float],
    keypoint_progress: list[float],
    rewards: np.ndarray,
    output_dir: str | Path,
    render_video: bool,
    render_fps: float | None,
    render_max_frames: int,
    artifact_basename: str | None,
) -> tuple[str | None, str]:
    output_root = Path(output_dir)
    output_root.mkdir(parents=True, exist_ok=True)
    if artifact_basename is None:
        prefix = (
            f"{_safe_path_component(episode.robot_id)}_episode_"
            f"{_safe_path_component(episode.episode_id)}_vlm_reward"
        )
    else:
        prefix = _safe_path_component(artifact_basename)
    json_path = output_root / f"{prefix}.json"
    video_path = output_root / f"{prefix}.mp4"

    chunks = [
        _chunk_record(chunk, reward=float(reward))
        for chunk, reward in zip(episode.chunks, rewards, strict=True)
    ]
    json_record = {
        "prediction_valid": True,
        "episode_id": episode.episode_id,
        "robot_id": episode.robot_id,
        "manifest_path": episode.manifest_path,
        "original_manifest_path": episode.original_manifest_path,
        "video_path": episode.video_path,
        "task_instruction": task_instruction,
        "vla_instruction": episode.task_instruction,
        "sample_hz": episode.sample_hz,
        "frame_source": episode.frame_source,
        "source_frame_count": episode.frame_count,
        "timestamp_timebase": "episode_local_sec",
        "time_origin_sec": episode.time_origin_sec,
        "reward_mode": reward_mode,
        "pred_curve_point_times_sec": keypoint_times,
        "pred_curve_point_progress": keypoint_progress,
        "chunks": chunks,
        "response": response,
    }

    if not render_video:
        json_path.write_text(json.dumps(json_record, ensure_ascii=False, indent=2), encoding="utf-8")
        return None, str(json_path)

    frames = _load_render_frames(episode, response)
    if not frames:
        json_path.write_text(json.dumps(json_record, ensure_ascii=False, indent=2), encoding="utf-8")
        return None, str(json_path)

    duration_candidates = [float(frames[-1]["timestamp_sec"])]
    duration_candidates.extend(chunk.t_end for chunk in episode.chunks)
    duration_candidates.extend(keypoint_times)
    duration_sec = max(duration_candidates) if duration_candidates else 1.0
    fps = float(render_fps or episode.sample_hz or 2.0)
    fps = max(fps, 0.1)
    render_times = _render_timestamps(duration_sec, fps, render_max_frames)

    import imageio.v2 as imageio

    with imageio.get_writer(str(video_path), fps=fps, codec="libx264", quality=8, macro_block_size=16) as writer:
        for timestamp_sec in render_times:
            frame = _select_frame_at_time(frames, timestamp_sec)
            image = frame.get("image")
            if image is None:
                image = Image.open(Path(str(frame["path"])).resolve()).convert("RGB")
            rendered = _render_reward_frame(
                image,
                timestamp_sec=float(timestamp_sec),
                episode=episode,
                keypoint_times=keypoint_times,
                keypoint_progress=keypoint_progress,
                rewards=rewards,
                duration_sec=duration_sec,
            )
            writer.append_data(np.asarray(rendered, dtype=np.uint8))
    json_record["render_video_path"] = str(video_path)
    json_record["render_fps"] = fps
    json_record["render_frame_count"] = len(render_times)
    json_record["render_duration_sec"] = _rounded_time(duration_sec)
    json_record["source_frame_timestamps_sec"] = [
        _rounded_time(float(frame["timestamp_sec"])) for frame in frames
    ]
    json_path.write_text(json.dumps(json_record, ensure_ascii=False, indent=2), encoding="utf-8")
    return str(video_path), str(json_path)


def _write_invalid_prediction_artifact(
    *,
    episode: _EpisodeTrace,
    task_instruction: str | None,
    response: dict[str, Any],
    reward_mode: str,
    keypoint_times: list[float],
    keypoint_progress: list[float],
    error: Exception,
    output_dir: str | Path,
    artifact_basename: str | None,
) -> str:
    output_root = Path(output_dir)
    output_root.mkdir(parents=True, exist_ok=True)
    prefix = (
        _safe_path_component(artifact_basename)
        if artifact_basename is not None
        else (
            f"{_safe_path_component(episode.robot_id)}_episode_"
            f"{_safe_path_component(episode.episode_id)}_vlm_reward"
        )
    )
    json_path = output_root / f"{prefix}.json"
    record = {
        "prediction_valid": False,
        "validation_error": f"{type(error).__name__}: {error}",
        "episode_id": episode.episode_id,
        "robot_id": episode.robot_id,
        "manifest_path": episode.manifest_path,
        "original_manifest_path": episode.original_manifest_path,
        "video_path": episode.video_path,
        "task_instruction": task_instruction,
        "vla_instruction": episode.task_instruction,
        "sample_hz": episode.sample_hz,
        "frame_source": episode.frame_source,
        "source_frame_count": episode.frame_count,
        "timestamp_timebase": "episode_local_sec",
        "time_origin_sec": episode.time_origin_sec,
        "reward_mode": reward_mode,
        "pred_curve_point_times_sec": keypoint_times,
        "pred_curve_point_progress": keypoint_progress,
        "chunks": [_chunk_record(chunk) for chunk in episode.chunks],
        "response": response,
    }
    json_path.write_text(
        json.dumps(record, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return str(json_path)


def _extract_task_instruction(rollout_result: Any, env_id: int) -> str | None:
    if not rollout_result.obs:
        return None
    task_descriptions = rollout_result.obs[0].get("task_descriptions")
    if task_descriptions is None:
        return None
    if isinstance(task_descriptions, (list, tuple)) and env_id < len(task_descriptions):
        return str(task_descriptions[env_id])
    return str(task_descriptions)


def _collect_episode_traces(rollout_result: Any) -> list[_EpisodeTrace]:
    if not getattr(rollout_result, "env_infos", None):
        return []

    episodes: dict[tuple[int, str, str], _EpisodeTrace] = {}
    for rollout_step, env_info in enumerate(rollout_result.env_infos):
        robot_infos = env_info.get("robot_infos", []) if isinstance(env_info, dict) else []
        for env_id, robot_info in enumerate(robot_infos):
            if not isinstance(robot_info, dict):
                continue
            trace = robot_info.get("vlm_trace")
            if not isinstance(trace, dict) or not trace.get("enabled", False):
                continue
            chunk = trace.get("chunk")
            if not isinstance(chunk, dict):
                continue

            episode_id = str(trace.get("episode_id", "unknown"))
            robot_id = str(trace.get("robot_id", f"env_{env_id}"))
            key = (env_id, episode_id, robot_id)
            episode = episodes.get(key)
            if episode is None:
                episode = _EpisodeTrace(
                    env_id=env_id,
                    episode_id=episode_id,
                    robot_id=robot_id,
                    manifest_path=trace.get("manifest_path"),
                    video_path=trace.get("video_path"),
                    task_instruction=_extract_task_instruction(rollout_result, env_id),
                    sample_hz=float(trace["sample_hz"]) if trace.get("sample_hz") is not None else None,
                    frame_source=trace.get("frame_source"),
                    frame_count=int(trace.get("frame_count", 0)),
                )
                episodes[key] = episode

            episode.manifest_path = trace.get("manifest_path") or episode.manifest_path
            episode.video_path = trace.get("video_path") or episode.video_path
            episode.frame_source = trace.get("frame_source") or episode.frame_source
            episode.frame_count = max(
                episode.frame_count,
                int(trace.get("frame_count", 0)),
            )
            frames = trace.get("frames")
            if isinstance(frames, list):
                episode.frame_payloads.extend(frame for frame in frames if isinstance(frame, dict))
            episode.chunks.append(
                _ChunkTrace(
                    rollout_step=rollout_step,
                    env_id=env_id,
                    t_start=float(chunk["timestamp_start_sec"]),
                    t_end=float(chunk["timestamp_end_sec"]),
                    executed_count=int(chunk.get("executed_count", 1)),
                )
            )

    return list(episodes.values())


def _set_rollout_reward(rollout_result: Any, rollout_step: int, env_id: int, reward: float) -> None:
    rewards = np.asarray(rollout_result.rewards[rollout_step]).copy()
    if rewards.ndim != 1:
        raise ValueError(
            "VLM progress rewards currently support chunk-level rollout rewards "
            f"with shape [num_envs], got {rewards.shape}."
        )
    rewards[env_id] = float(reward)
    rollout_result.rewards[rollout_step] = rewards


def apply_vlm_progress_rewards(
    rollout_result: Any,
    client: VLMProgressRewardClient,
    *,
    beta: float,
    gamma_chunk: float,
    progress_scale: float = 0.01,
    reward_mode: str = "potential",
    prompt: str | None = None,
    task_instruction: str | None = None,
    task_plan: str | None = None,
    model_path: str | None = None,
    frame_output_dir: str | Path | None = None,
    use_rollout_obs_fallback: bool = True,
    render_output_dir: str | Path | None = None,
    render_reward_video: bool = False,
    render_fps: float | None = None,
    render_max_frames: int = 0,
    artifact_basename: str | None = None,
) -> dict[str, Any]:
    reward_mode = str(reward_mode)
    if reward_mode not in {"potential", "progress_minus_one"}:
        raise ValueError(
            f"Unknown VLM reward_mode {reward_mode!r}. "
            "Expected 'potential' or 'progress_minus_one'."
        )

    episodes = _collect_episode_traces(rollout_result)
    if not episodes:
        raise RuntimeError("No VLM episode traces were found in rollout env_infos.")

    episode_returns: dict[int, float] = {}
    reward_values: list[float] = []
    video_paths: list[str] = []
    json_paths: list[str] = []
    frame_sources: list[str] = []
    source_frame_counts: list[int] = []
    for episode in episodes:
        reward_task_instruction = (
            str(task_instruction).strip()
            if task_instruction is not None
            else episode.task_instruction
        )
        if not reward_task_instruction:
            raise RuntimeError(
                "VLAC-Cut task instruction is empty. Set "
                "algorithm.vlm_reward.task_instruction or provide an ARX instruction."
            )
        timebase_resolved = False
        if episode.frame_payloads:
            output_dir = frame_output_dir or render_output_dir
            if output_dir is None:
                raise RuntimeError(
                    "VLM trace contains transferred frames, but no frame_output_dir "
                    "or render_output_dir was provided."
                )
            local_manifest_path = _materialize_trace_frames(
                episode,
                frame_output_dir=output_dir,
            )
            if local_manifest_path is not None:
                episode.manifest_path = local_manifest_path
                timebase_resolved = True
        elif (
            use_rollout_obs_fallback
            and not episode.video_path
            and (
                not episode.manifest_path
                or not Path(str(episode.manifest_path)).exists()
            )
        ):
            output_dir = frame_output_dir or render_output_dir
            if output_dir is None:
                raise RuntimeError(
                    "VLM trace manifest is not readable on this server, but no "
                    "frame_output_dir or render_output_dir was provided for "
                    "rollout observation fallback."
                )
            local_manifest_path = _materialize_rollout_obs_frames(
                episode,
                rollout_result,
                frame_output_dir=output_dir,
            )
            if local_manifest_path is not None:
                episode.manifest_path = local_manifest_path
                timebase_resolved = True

        if not timebase_resolved and episode.manifest_path and Path(str(episode.manifest_path)).exists():
            _normalize_readable_manifest(
                episode,
                frame_output_dir=frame_output_dir or render_output_dir,
            )
            timebase_resolved = True
        if not timebase_resolved:
            _apply_episode_timebase(
                episode,
                time_origin_sec=0.0,
                frame_source="video_path" if episode.video_path else None,
                frame_count=0,
            )

        payload = {
            "episode_id": episode.episode_id,
            "robot_id": episode.robot_id,
            "manifest_path": episode.manifest_path,
            "video_path": episode.video_path,
            "task_instruction": reward_task_instruction,
            "task_plan": task_plan,
            "model_path": model_path,
            "sample_hz": episode.sample_hz,
            "chunk_timestamps": [
                _chunk_record(chunk)
                for chunk in episode.chunks
            ],
        }
        if prompt is not None:
            payload["prompt"] = str(prompt)
        response = client.score_episode(payload)
        _validate_vlm_input_timebase(episode, response)
        if response.get("input_frame_count") is not None:
            episode.frame_count = max(
                episode.frame_count,
                int(response["input_frame_count"]),
            )
        if episode.frame_source is None and episode.video_path:
            episode.frame_source = "video_path"
        keypoint_times, keypoint_progress = parse_progress_response(response)
        try:
            if reward_mode == "potential":
                rewards = compute_potential_rewards(
                    [chunk.t_start for chunk in episode.chunks],
                    [chunk.t_end for chunk in episode.chunks],
                    keypoint_times,
                    keypoint_progress,
                    beta=beta,
                    gamma_chunk=gamma_chunk,
                    progress_scale=progress_scale,
                )
            elif reward_mode == "progress_minus_one":
                rewards = compute_progress_minus_one_rewards(
                    [chunk.t_end for chunk in episode.chunks],
                    keypoint_times,
                    keypoint_progress,
                    beta=beta,
                )
            else:
                raise AssertionError(f"Unhandled VLM reward_mode {reward_mode!r}")
        except Exception as error:
            if render_output_dir is not None:
                invalid_basename = artifact_basename
                if invalid_basename is not None and len(episodes) > 1:
                    invalid_basename = (
                        f"{invalid_basename}_"
                        f"{_safe_path_component(episode.episode_id)}"
                    )
                _write_invalid_prediction_artifact(
                    episode=episode,
                    task_instruction=reward_task_instruction,
                    response=response,
                    reward_mode=reward_mode,
                    keypoint_times=keypoint_times,
                    keypoint_progress=keypoint_progress,
                    error=error,
                    output_dir=render_output_dir,
                    artifact_basename=invalid_basename,
                )
            raise
        for chunk, reward in zip(episode.chunks, rewards, strict=True):
            _set_rollout_reward(rollout_result, chunk.rollout_step, chunk.env_id, float(reward))
        episode_returns[episode.env_id] = float(np.sum(rewards))
        reward_values.extend(float(x) for x in rewards)
        frame_sources.append(str(episode.frame_source or "unknown"))
        source_frame_counts.append(int(episode.frame_count))
        if render_output_dir is not None:
            episode_basename = artifact_basename
            if episode_basename is not None and len(episodes) > 1:
                episode_basename = (
                    f"{episode_basename}_{_safe_path_component(episode.episode_id)}"
                )
            video_path, json_path = _write_reward_artifacts(
                episode=episode,
                task_instruction=reward_task_instruction,
                response=response,
                reward_mode=reward_mode,
                keypoint_times=keypoint_times,
                keypoint_progress=keypoint_progress,
                rewards=rewards,
                output_dir=render_output_dir,
                render_video=bool(render_reward_video),
                render_fps=render_fps,
                render_max_frames=int(render_max_frames),
                artifact_basename=episode_basename,
            )
            if video_path is not None:
                video_paths.append(video_path)
            json_paths.append(json_path)

    return {
        "vlm_episode_count": len(episodes),
        "vlm_reward_mean": float(np.mean(reward_values)) if reward_values else 0.0,
        "vlm_reward_std": float(np.std(reward_values)) if reward_values else 0.0,
        "episode_returns": episode_returns,
        "vlm_reward_video_paths": video_paths,
        "vlm_reward_json_paths": json_paths,
        "vlm_reward_frame_sources": frame_sources,
        "vlm_reward_source_frame_counts": source_frame_counts,
    }

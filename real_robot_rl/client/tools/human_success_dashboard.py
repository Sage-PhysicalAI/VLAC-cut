#!/usr/bin/env python3
"""Serve a read-only rolling human-success dashboard for ARX rollouts."""

from __future__ import annotations

import argparse
import json
import logging
import shutil
import struct
import subprocess
import threading
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse


LOGGER = logging.getLogger("human_success_dashboard")
DEFAULT_LABEL_DIR = Path("logs/oopsie_rollouts_operator_labels")
DEFAULT_OOPSIE_DIR = Path("logs/oopsie_rollouts")
DEFAULT_WINDOW = 10
DEFAULT_SESSION_GAP_MINUTES = 30.0
MAX_WINDOW = 1000


@dataclass(frozen=True)
class HumanLabel:
    episode_id: int
    success: bool
    label_value: str
    end_reason: str
    instruction: str
    labeled_at_unix_sec: float
    oopsie_episode_id: str
    path: str


@dataclass(frozen=True)
class ExperimentSpec:
    name: str
    episode_ids: frozenset[int]
    episode_id_expression: str


def _parse_episode_ids(expression: str) -> frozenset[int]:
    episode_ids: set[int] = set()
    for raw_part in expression.split(","):
        part = raw_part.strip()
        if not part:
            raise ValueError(f"invalid empty episode range in {expression!r}")
        bounds = part.split("-")
        if len(bounds) == 1:
            start = end = int(bounds[0])
        elif len(bounds) == 2:
            start, end = (int(value) for value in bounds)
        else:
            raise ValueError(f"invalid episode range {part!r}")
        if start < 0 or end < start:
            raise ValueError(f"invalid episode range {part!r}")
        episode_ids.update(range(start, end + 1))
    if not episode_ids:
        raise ValueError("an experiment must contain at least one episode")
    return frozenset(episode_ids)


def parse_experiment_specs(
    raw_specs: list[list[str]] | None,
) -> tuple[ExperimentSpec, ...]:
    specs: list[ExperimentSpec] = []
    names: set[str] = set()
    for raw_name, raw_expression in raw_specs or []:
        name = raw_name.strip()
        expression = raw_expression.strip()
        if not name:
            raise ValueError("experiment name must not be empty")
        if name in names:
            raise ValueError(f"duplicate experiment name: {name}")
        specs.append(
            ExperimentSpec(
                name=name,
                episode_ids=_parse_episode_ids(expression),
                episode_id_expression=expression,
            )
        )
        names.add(name)
    return tuple(specs)


def load_labels(label_dir: Path) -> tuple[list[HumanLabel], list[str]]:
    labels: list[HumanLabel] = []
    warnings: list[str] = []
    for path in sorted(label_dir.glob("*.label.json")):
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
            if payload.get("schema") != "arx_operator_episode_label_v1":
                raise ValueError("unsupported schema")
            human_label = int(payload["human_label"])
            if human_label not in (0, 1):
                raise ValueError(f"human_label must be 0 or 1, got {human_label}")
            labels.append(
                HumanLabel(
                    episode_id=int(payload["episode_id"]),
                    success=bool(human_label),
                    label_value=str(payload.get("label_value", "")),
                    end_reason=str(payload.get("episode_end_reason", "")),
                    instruction=str(payload.get("instruction", "")),
                    labeled_at_unix_sec=float(payload["labeled_at_unix_sec"]),
                    oopsie_episode_id=str(
                        payload.get(
                            "oopsie_episode_id",
                            path.name.removesuffix(".label.json"),
                        )
                    ),
                    path=str(path),
                )
            )
        except (OSError, TypeError, ValueError, KeyError, json.JSONDecodeError) as exc:
            warnings.append(f"{path.name}: {exc}")
    labels.sort(key=lambda label: (label.labeled_at_unix_sec, label.episode_id))
    return labels, warnings


def select_latest_session(
    labels: list[HumanLabel],
    *,
    gap_seconds: float,
) -> list[HumanLabel]:
    if not labels:
        return []
    session_start = 0
    for index in range(1, len(labels)):
        previous = labels[index - 1]
        current = labels[index]
        time_gap = current.labeled_at_unix_sec - previous.labeled_at_unix_sec
        episode_reset = current.episode_id <= previous.episode_id
        if (gap_seconds > 0 and time_gap > gap_seconds) or episode_reset:
            session_start = index
    return labels[session_start:]


def rolling_success_rates(
    labels: list[HumanLabel],
    window: int,
) -> list[float | None]:
    if window < 1:
        raise ValueError("window must be at least 1")
    rates: list[float | None] = []
    rolling_total = 0
    values: list[int] = []
    for label in labels:
        value = int(label.success)
        values.append(value)
        rolling_total += value
        if len(values) > window:
            rolling_total -= values[-window - 1]
        rates.append(
            100.0 * rolling_total / window if len(values) >= window else None
        )
    return rates


def read_mp4_duration_seconds(path: Path) -> float:
    def boxes(stream: Any, end: int) -> Any:
        while stream.tell() + 8 <= end:
            start = stream.tell()
            size, box_type = struct.unpack(">I4s", stream.read(8))
            header_size = 8
            if size == 1:
                size = struct.unpack(">Q", stream.read(8))[0]
                header_size = 16
            elif size == 0:
                size = end - start
            box_end = start + size
            if size < header_size or box_end > end:
                raise ValueError(f"invalid MP4 box in {path}")
            yield box_type, stream.tell(), box_end
            stream.seek(box_end)

    with path.open("rb") as stream:
        file_size = path.stat().st_size
        for box_type, payload_start, box_end in boxes(stream, file_size):
            if box_type != b"moov":
                continue
            stream.seek(payload_start)
            for child_type, child_payload_start, child_end in boxes(stream, box_end):
                if child_type != b"mvhd":
                    continue
                stream.seek(child_payload_start)
                version = stream.read(1)
                stream.read(3)
                if version == b"\x00":
                    stream.read(8)
                    timescale, duration = struct.unpack(">II", stream.read(8))
                elif version == b"\x01":
                    stream.read(16)
                    timescale = struct.unpack(">I", stream.read(4))[0]
                    duration = struct.unpack(">Q", stream.read(8))[0]
                else:
                    raise ValueError(f"unsupported MP4 mvhd version in {path}")
                if timescale <= 0:
                    raise ValueError(f"invalid MP4 timescale in {path}")
                return duration / timescale
    raise ValueError(f"MP4 duration metadata not found in {path}")


def _build_experiment_data(
    session: list[HumanLabel],
    *,
    name: str,
    window: int,
    oopsie_dir: Path | None,
    spec: ExperimentSpec | None,
) -> dict[str, Any]:
    rates = rolling_success_rates(session, window)
    success_count = sum(label.success for label in session)
    successful_lengths: list[float] = []
    missing_successful_lengths = 0
    points = []
    for order, (label, rolling_rate) in enumerate(zip(session, rates), start=1):
        episode_length_seconds = None
        if label.success and oopsie_dir is not None:
            video_path = oopsie_dir / f"{label.oopsie_episode_id}_main_image.mp4"
            try:
                episode_length_seconds = read_mp4_duration_seconds(video_path)
                successful_lengths.append(episode_length_seconds)
            except (OSError, ValueError, struct.error):
                missing_successful_lengths += 1
        points.append(
            {
                "order": order,
                "episode_id": label.episode_id,
                "human_label": int(label.success),
                "human_success": label.success,
                "label_value": label.label_value,
                "episode_end_reason": label.end_reason,
                "instruction": label.instruction,
                "labeled_at": datetime.fromtimestamp(
                    label.labeled_at_unix_sec,
                    tz=timezone.utc,
                ).astimezone().isoformat(timespec="seconds"),
                "rolling_success_rate": (
                    round(rolling_rate, 6) if rolling_rate is not None else None
                ),
                "episode_length_seconds": (
                    round(episode_length_seconds, 6)
                    if episode_length_seconds is not None
                    else None
                ),
            }
        )

    count = len(session)
    result = {
        "name": name,
        "instructions": sorted(
            {label.instruction for label in session if label.instruction}
        ),
        "session": {
            "count": count,
            "first_episode_id": session[0].episode_id if session else None,
            "last_episode_id": session[-1].episode_id if session else None,
            "started_at": (
                datetime.fromtimestamp(
                    session[0].labeled_at_unix_sec,
                    tz=timezone.utc,
                ).astimezone().isoformat(timespec="seconds")
                if session
                else None
            ),
            "ended_at": (
                datetime.fromtimestamp(
                    session[-1].labeled_at_unix_sec,
                    tz=timezone.utc,
                ).astimezone().isoformat(timespec="seconds")
                if session
                else None
            ),
        },
        "summary": {
            "success": success_count,
            "failure": count - success_count,
            "success_rate": round(100.0 * success_count / count, 6) if count else None,
            "current_rolling_success_rate": rates[-1] if rates else None,
            "successful_episode_lengths": {
                "count": len(successful_lengths),
                "missing": missing_successful_lengths,
                "mean_seconds": (
                    round(sum(successful_lengths) / len(successful_lengths), 6)
                    if successful_lengths
                    else None
                ),
            },
        },
        "points": points,
    }
    if spec is not None:
        matched_ids = {label.episode_id for label in session}
        result["definition"] = {
            "episode_ids": spec.episode_id_expression,
            "expected_count": len(spec.episode_ids),
            "matched_count": len(matched_ids),
            "missing_episode_ids": sorted(spec.episode_ids - matched_ids),
        }
    return result


def _optional_delta(current: float | None, baseline: float | None) -> float | None:
    if current is None or baseline is None:
        return None
    return round(current - baseline, 6)


def _build_comparison(experiments: list[dict[str, Any]]) -> dict[str, Any] | None:
    if len(experiments) < 2:
        return None
    baseline = experiments[0]
    current = experiments[-1]
    baseline_summary = baseline["summary"]
    current_summary = current["summary"]
    return {
        "baseline_name": baseline["name"],
        "current_name": current["name"],
        "success_count_delta": current_summary["success"] - baseline_summary["success"],
        "failure_count_delta": current_summary["failure"] - baseline_summary["failure"],
        "success_rate_delta_pp": _optional_delta(
            current_summary["success_rate"], baseline_summary["success_rate"]
        ),
        "current_rolling_success_rate_delta_pp": _optional_delta(
            current_summary["current_rolling_success_rate"],
            baseline_summary["current_rolling_success_rate"],
        ),
        "mean_successful_episode_length_delta_seconds": _optional_delta(
            current_summary["successful_episode_lengths"]["mean_seconds"],
            baseline_summary["successful_episode_lengths"]["mean_seconds"],
        ),
    }


def build_dashboard_data(
    label_dir: Path,
    *,
    window: int,
    session_gap_seconds: float,
    oopsie_dir: Path | None = None,
    experiment_specs: tuple[ExperimentSpec, ...] = (),
) -> dict[str, Any]:
    labels, warnings = load_labels(label_dir)
    if experiment_specs:
        experiments = [
            _build_experiment_data(
                [label for label in labels if label.episode_id in spec.episode_ids],
                name=spec.name,
                window=window,
                oopsie_dir=oopsie_dir,
                spec=spec,
            )
            for spec in experiment_specs
        ]
    else:
        session = select_latest_session(labels, gap_seconds=session_gap_seconds)
        experiments = [
            _build_experiment_data(
                session,
                name="最近一次实验",
                window=window,
                oopsie_dir=oopsie_dir,
                spec=None,
            )
        ]
    current = experiments[-1]
    task_instructions = sorted(
        {
            instruction
            for experiment in experiments
            for instruction in experiment["instructions"]
        }
    )
    return {
        "generated_at": datetime.now(tz=timezone.utc).astimezone().isoformat(
            timespec="seconds"
        ),
        "label_dir": str(label_dir.resolve()),
        "window": window,
        "session_gap_seconds": session_gap_seconds,
        "total_label_files": len(labels),
        "skipped_files": len(warnings),
        "warnings": warnings,
        "experiments": experiments,
        "task_instructions": task_instructions,
        "task_consistent": len(task_instructions) <= 1,
        "comparison": _build_comparison(experiments),
        "current_experiment_name": current["name"],
        "session": current["session"],
        "summary": current["summary"],
        "points": current["points"],
    }


def _run_oopsie_json(
    executable: str,
    *args: str,
    timeout_seconds: float = 180.0,
) -> tuple[dict[str, Any] | None, str | None, int | None]:
    resolved = shutil.which(executable) if "/" not in executable else executable
    if not resolved:
        return None, f"找不到 Oopsie CLI：{executable}", None
    try:
        result = subprocess.run(
            [resolved, *args],
            check=False,
            capture_output=True,
            text=True,
            timeout=timeout_seconds,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        return None, str(exc), None
    try:
        payload = json.loads(result.stdout)
    except json.JSONDecodeError:
        detail = result.stderr.strip() or result.stdout.strip() or "没有 JSON 输出"
        return None, detail, result.returncode
    return payload, None, result.returncode


def summarize_oopsie_readiness(
    labels: list[HumanLabel],
    *,
    oopsie_dir: Path,
    validation: dict[str, Any] | None,
    validation_error: str | None,
    validation_returncode: int | None,
    config: dict[str, Any] | None,
    config_error: str | None,
) -> dict[str, Any]:
    h5_stems = {path.stem for path in oopsie_dir.glob("*.h5")}
    labels_by_stem = {label.oopsie_episode_id: label for label in labels}
    validation_episodes = validation.get("episodes", []) if validation else []
    passed_stems = {
        Path(str(item.get("episode", ""))).stem
        for item in validation_episodes
        if item.get("passed") is True
    }
    failed_episodes = [
        item for item in validation_episodes if item.get("passed") is not True
    ]
    validated_labels = [
        labels_by_stem[stem]
        for stem in sorted(passed_stems)
        if stem in labels_by_stem
    ]
    excluded_labels = [
        label for stem, label in labels_by_stem.items() if stem not in h5_stems
    ]
    orphan_h5 = sorted(h5_stems - labels_by_stem.keys())
    validated_success = sum(label.success for label in validated_labels)
    validated_count = len(validated_labels)

    validator_total = int(validation.get("total", 0)) if validation else 0
    validator_passed = int(validation.get("passed", 0)) if validation else 0
    validator_failed = int(validation.get("failed", 0)) if validation else 0
    data_ready = bool(
        validation
        and validation_returncode == 0
        and validator_total > 0
        and validator_passed == validator_total
        and validator_failed == 0
    )
    credentials = config.get("credentials", {}) if config else {}
    lab_id = credentials.get("lab_id")
    credentials_ready = bool(lab_id and credentials.get("hf_token"))
    ready_to_upload = data_ready and credentials_ready
    if ready_to_upload:
        status = "ready"
    elif data_ready:
        status = "credentials_required"
    elif validation_error:
        status = "validator_unavailable"
    else:
        status = "blocked"

    return {
        "checked_at": datetime.now(tz=timezone.utc).astimezone().isoformat(
            timespec="seconds"
        ),
        "oopsie_dir": str(oopsie_dir.resolve()),
        "status": status,
        "data_ready": data_ready,
        "credentials_ready": credentials_ready,
        "ready_to_upload": ready_to_upload,
        "validator": {
            "total": validator_total,
            "passed": validator_passed,
            "failed": validator_failed,
            "error": validation_error,
            "returncode": validation_returncode,
        },
        "credentials": {
            "lab_id": lab_id,
            "configured": credentials_ready,
            "error": config_error,
        },
        "validated_labels": {
            "count": validated_count,
            "success": validated_success,
            "failure": validated_count - validated_success,
            "success_rate": (
                round(100.0 * validated_success / validated_count, 6)
                if validated_count
                else None
            ),
        },
        "excluded_labels": [
            {
                "episode_id": label.episode_id,
                "oopsie_episode_id": label.oopsie_episode_id,
                "human_label": int(label.success),
                "label_value": label.label_value,
                "reason": "人工标签存在，但提交目录中没有对应 HDF5",
            }
            for label in sorted(excluded_labels, key=lambda item: item.episode_id)
        ],
        "orphan_h5": orphan_h5,
        "failed_episodes": failed_episodes,
    }


def build_oopsie_readiness(
    labels: list[HumanLabel],
    *,
    oopsie_dir: Path,
    executable: str,
) -> dict[str, Any]:
    validation, validation_error, validation_returncode = _run_oopsie_json(
        executable,
        "validate",
        "--path",
        str(oopsie_dir),
        "--json",
    )
    config, config_error, _ = _run_oopsie_json(
        executable,
        "show-config",
        "--json",
        timeout_seconds=15.0,
    )
    return summarize_oopsie_readiness(
        labels,
        oopsie_dir=oopsie_dir,
        validation=validation,
        validation_error=validation_error,
        validation_returncode=validation_returncode,
        config=config,
        config_error=config_error,
    )


def make_handler(
    *,
    label_dir: Path,
    html_path: Path,
    default_window: int,
    refresh_seconds: float,
    session_gap_seconds: float,
    oopsie_dir: Path,
    oopsie_executable: str,
    oopsie_refresh_seconds: float,
    experiment_specs: tuple[ExperimentSpec, ...] = (),
) -> type[BaseHTTPRequestHandler]:
    html = html_path.read_text(encoding="utf-8")
    html = html.replace("__DEFAULT_WINDOW__", str(default_window))
    html = html.replace("__REFRESH_MILLISECONDS__", str(int(refresh_seconds * 1000)))
    readiness_cache: dict[str, Any] = {}
    readiness_lock = threading.Lock()

    def get_oopsie_readiness(labels: list[HumanLabel]) -> dict[str, Any]:
        now = time.monotonic()
        with readiness_lock:
            if now - readiness_cache.get("time", float("-inf")) >= oopsie_refresh_seconds:
                readiness_cache["payload"] = build_oopsie_readiness(
                    labels,
                    oopsie_dir=oopsie_dir,
                    executable=oopsie_executable,
                )
                readiness_cache["time"] = now
            return readiness_cache["payload"]

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:  # noqa: N802 - BaseHTTPRequestHandler API.
            parsed = urlparse(self.path)
            if parsed.path == "/":
                self._send(HTTPStatus.OK, html.encode("utf-8"), "text/html; charset=utf-8")
                return
            if parsed.path == "/health":
                self._send_json(HTTPStatus.OK, {"status": "ok"})
                return
            if parsed.path == "/api/data":
                try:
                    query = parse_qs(parsed.query)
                    window = int(query.get("window", [default_window])[0])
                    if window < 1 or window > MAX_WINDOW:
                        raise ValueError(f"window must be in [1, {MAX_WINDOW}]")
                    payload = build_dashboard_data(
                        label_dir,
                        window=window,
                        session_gap_seconds=session_gap_seconds,
                        oopsie_dir=oopsie_dir,
                        experiment_specs=experiment_specs,
                    )
                    labels, _ = load_labels(label_dir)
                    if experiment_specs:
                        current_ids = experiment_specs[-1].episode_ids
                        session_labels = [
                            label for label in labels if label.episode_id in current_ids
                        ]
                    else:
                        session_labels = select_latest_session(
                            labels,
                            gap_seconds=session_gap_seconds,
                        )
                    payload["oopsie_readiness"] = get_oopsie_readiness(session_labels)
                except ValueError as exc:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
                    return
                self._send_json(HTTPStatus.OK, payload)
                return
            self._send_json(HTTPStatus.NOT_FOUND, {"error": "not found"})

        def _send_json(self, status: HTTPStatus, payload: dict[str, Any]) -> None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self._send(status, body, "application/json; charset=utf-8")

        def _send(self, status: HTTPStatus, body: bytes, content_type: str) -> None:
            self.send_response(status.value)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, fmt: str, *args: Any) -> None:
            LOGGER.debug("%s - %s", self.address_string(), fmt % args)

    return Handler


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Serve rolling success rates from persisted ARX operator labels"
    )
    parser.add_argument("--label-dir", type=Path, default=DEFAULT_LABEL_DIR)
    parser.add_argument("--oopsie-dir", type=Path, default=DEFAULT_OOPSIE_DIR)
    parser.add_argument("--oopsie-executable", default="oopsie-data")
    parser.add_argument("--oopsie-refresh-seconds", type=float, default=60.0)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7002)
    parser.add_argument("--window", type=int, default=DEFAULT_WINDOW)
    parser.add_argument("--refresh-seconds", type=float, default=5.0)
    parser.add_argument(
        "--session-gap-minutes",
        type=float,
        default=DEFAULT_SESSION_GAP_MINUTES,
        help="Split sessions after this idle gap; 0 disables time-based splitting",
    )
    parser.add_argument(
        "--experiment",
        action="append",
        nargs=2,
        metavar=("NAME", "EPISODES"),
        help=(
            "Compare an explicitly named episode set; repeat for each experiment. "
            "EPISODES accepts comma-separated IDs/ranges such as 1-10,15,20-30."
        ),
    )
    parser.add_argument("--log-level", default="INFO")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    logging.basicConfig(
        level=getattr(logging, str(args.log_level).upper(), logging.INFO),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    if args.window < 1 or args.window > MAX_WINDOW:
        raise SystemExit(f"--window must be in [1, {MAX_WINDOW}]")
    if args.refresh_seconds <= 0:
        raise SystemExit("--refresh-seconds must be > 0")
    if args.session_gap_minutes < 0:
        raise SystemExit("--session-gap-minutes must be >= 0")
    if args.oopsie_refresh_seconds <= 0:
        raise SystemExit("--oopsie-refresh-seconds must be > 0")
    try:
        experiment_specs = parse_experiment_specs(args.experiment)
    except ValueError as exc:
        raise SystemExit(f"invalid --experiment: {exc}") from exc
    html_path = Path(__file__).with_name("human_success_dashboard.html")
    handler = make_handler(
        label_dir=args.label_dir,
        html_path=html_path,
        default_window=args.window,
        refresh_seconds=args.refresh_seconds,
        session_gap_seconds=args.session_gap_minutes * 60.0,
        oopsie_dir=args.oopsie_dir,
        oopsie_executable=args.oopsie_executable,
        oopsie_refresh_seconds=args.oopsie_refresh_seconds,
        experiment_specs=experiment_specs,
    )
    server = ThreadingHTTPServer((args.host, args.port), handler)
    LOGGER.info(
        "Human success dashboard: http://%s:%d (labels=%s, oopsie=%s, experiments=%d)",
        args.host,
        args.port,
        args.label_dir,
        args.oopsie_dir,
        len(experiment_specs),
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        LOGGER.info("Dashboard stopped")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()

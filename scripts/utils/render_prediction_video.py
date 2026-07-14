#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

THIS_DIR = Path(__file__).resolve().parent
REPO_ROOT = THIS_DIR.parents[1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Render a predicted-progress preview video from a VLAC-Cut JSONL output.",
    )
    parser.add_argument(
        "--input-jsonl",
        type=Path,
        required=True,
        help="Path to the VLAC-Cut JSONL output.",
    )
    parser.add_argument(
        "--video-path",
        type=Path,
        default=None,
        help="Optional input video override. Defaults to the video_path stored in the JSONL row.",
    )
    parser.add_argument(
        "--output-video",
        type=Path,
        default=None,
        help="Optional output path. Defaults to <input_jsonl_stem>_pred_progress.mp4",
    )
    parser.add_argument(
        "--panel-height",
        type=int,
        default=260,
        help="Height in pixels for the lower progress panel.",
    )
    return parser.parse_args()


def load_row(path: Path) -> dict:
    lines = path.read_text(encoding="utf-8").splitlines()
    if not lines:
        raise SystemExit(f"Empty JSONL file: {path}")
    return json.loads(lines[0])


def resolve_video_path(path_arg: Path | None, row: dict) -> Path:
    if path_arg is not None:
        path = path_arg.resolve()
        if not path.exists():
            raise SystemExit(f"Missing video: {path}")
        return path

    row_video_path = row.get("video_path")
    if not row_video_path:
        raise SystemExit("Missing video_path in JSONL row. Pass --video-path explicitly.")
    candidate = Path(str(row_video_path))
    if candidate.is_absolute():
        path = candidate
    else:
        path = (REPO_ROOT / candidate).resolve()
    if not path.exists():
        raise SystemExit(f"Missing video resolved from JSONL row: {path}")
    return path


def render_preview(
    *,
    row: dict,
    video_path: Path,
    output_path: Path,
    panel_height: int,
) -> None:
    try:
        import cv2  # type: ignore
    except ImportError as exc:
        raise SystemExit(
            "Missing dependency: opencv-python is required for preview video rendering."
        ) from exc
    try:
        import numpy as np
    except ImportError as exc:
        raise SystemExit("Missing dependency: numpy is required for preview video rendering.") from exc

    pred_times = [float(x) for x in row.get("pred_curve_point_times_sec", [])]
    pred_vals = [float(x) for x in row.get("pred_curve_point_progress", [])]
    if not pred_times or not pred_vals:
        raise SystemExit("No predicted progress points found in JSONL row.")

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise SystemExit(f"Failed to open video: {video_path}")

    fps = float(cap.get(cv2.CAP_PROP_FPS))
    frame_count = int(round(cap.get(cv2.CAP_PROP_FRAME_COUNT)))
    frame_w = int(round(cap.get(cv2.CAP_PROP_FRAME_WIDTH)))
    frame_h = int(round(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    if fps <= 0 or frame_count <= 0 or frame_w <= 0 or frame_h <= 0:
        cap.release()
        raise SystemExit(
            f"Invalid decoded video stats from {video_path}: fps={fps}, frames={frame_count}, "
            f"width={frame_w}, height={frame_h}"
        )

    total_h = frame_h + panel_height
    writer = cv2.VideoWriter(str(output_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (frame_w, total_h))
    if not writer.isOpened():
        cap.release()
        raise SystemExit(f"Failed to open output video writer: {output_path}")

    duration = max(0.0, (frame_count - 1) / fps)
    dense_t = np.arange(frame_count, dtype=np.float32) / fps
    dense_v = np.interp(
        dense_t,
        np.array(pred_times, dtype=np.float32),
        np.array(pred_vals, dtype=np.float32),
        left=float(pred_vals[0]),
        right=float(pred_vals[-1]),
    )

    y_min = min(-40.0, math.floor(min(pred_vals) / 10.0) * 10.0 - 10.0)
    y_max = max(100.0, math.ceil(max(pred_vals) / 10.0) * 10.0 + 10.0)
    left, right, top, bottom = 78, 24, 28, 52
    chart_x0, chart_x1 = left, frame_w - right
    chart_y0, chart_y1 = frame_h + top, total_h - bottom
    tick_vals = np.linspace(y_min, y_max, num=6)
    title = str(row.get("example_id") or video_path.stem)

    def map_x(t: float) -> int:
        if duration <= 1e-9:
            return chart_x0
        return int(round(chart_x0 + (chart_x1 - chart_x0) * (t / duration)))

    def map_y(v: float) -> int:
        ratio = (v - y_min) / max(1e-9, (y_max - y_min))
        return int(round(chart_y1 - ratio * (chart_y1 - chart_y0)))

    try:
        idx = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if idx >= frame_count:
                break

            canvas = np.full((total_h, frame_w, 3), 255, dtype=np.uint8)
            canvas[:frame_h, :, :] = frame

            cv2.putText(
                canvas,
                f"{title} predicted progress so far",
                (18, frame_h + 22),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (20, 20, 20),
                2,
                cv2.LINE_AA,
            )
            cv2.rectangle(canvas, (chart_x0, chart_y0), (chart_x1, chart_y1), (210, 210, 210), 1)

            for tick in tick_vals:
                y = map_y(float(tick))
                cv2.line(canvas, (chart_x0, y), (chart_x1, y), (238, 238, 238), 1)
                cv2.putText(
                    canvas,
                    f"{int(round(tick))}",
                    (12, y + 5),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.44,
                    (90, 90, 90),
                    1,
                    cv2.LINE_AA,
                )

            for frac in np.linspace(0.0, 1.0, num=5):
                t_mark = duration * frac
                x = map_x(float(t_mark))
                cv2.line(canvas, (x, chart_y0), (x, chart_y1), (245, 245, 245), 1)
                cv2.putText(
                    canvas,
                    f"{t_mark:.1f}s",
                    (x - 16, total_h - 16),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.42,
                    (100, 100, 100),
                    1,
                    cv2.LINE_AA,
                )

            current_t = float(dense_t[idx])
            current_v = float(dense_v[idx])
            pts = [[map_x(float(dense_t[j])), map_y(float(dense_v[j]))] for j in range(idx + 1)]
            if len(pts) >= 2:
                cv2.polylines(canvas, [np.array(pts, dtype=np.int32)], False, (0, 140, 255), 3, cv2.LINE_AA)
            elif len(pts) == 1:
                cv2.circle(canvas, tuple(pts[0]), 3, (0, 140, 255), -1, cv2.LINE_AA)

            for t, v in zip(pred_times, pred_vals):
                if t <= current_t + 1e-6:
                    cv2.circle(canvas, (map_x(t), map_y(v)), 5, (20, 20, 20), -1, cv2.LINE_AA)

            cx, cy = map_x(current_t), map_y(current_v)
            cv2.line(canvas, (cx, chart_y0), (cx, chart_y1), (120, 120, 120), 1)
            cv2.circle(canvas, (cx, cy), 6, (0, 90, 220), -1, cv2.LINE_AA)
            cv2.putText(
                canvas,
                f"time={current_t:.2f}s  pred={current_v:.1f}%",
                (frame_w - 340, frame_h + 22),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (30, 30, 30),
                2,
                cv2.LINE_AA,
            )

            writer.write(canvas)
            idx += 1
    finally:
        cap.release()
        writer.release()


def main() -> int:
    args = parse_args()
    input_jsonl = args.input_jsonl.resolve()
    if not input_jsonl.exists():
        raise SystemExit(f"Missing JSONL: {input_jsonl}")
    row = load_row(input_jsonl)
    video_path = resolve_video_path(args.video_path, row)
    output_path = args.output_video or input_jsonl.with_name(f"{input_jsonl.stem}_pred_progress.mp4")
    output_path.parent.mkdir(parents=True, exist_ok=True)

    render_preview(
        row=row,
        video_path=video_path,
        output_path=output_path,
        panel_height=args.panel_height,
    )
    print(f"input_jsonl={input_jsonl}")
    print(f"video_path={video_path}")
    print(f"output_video={output_path.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

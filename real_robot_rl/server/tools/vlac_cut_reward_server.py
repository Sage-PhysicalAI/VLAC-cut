#!/usr/bin/env python3
from __future__ import annotations

import argparse
import importlib.util
import json
import logging
import shutil
import tempfile
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any


LOGGER = logging.getLogger("vlac_cut_reward_server")


def _load_quick_start(model_path: Path) -> Any:
    quick_start_path = model_path / "quick_start" / "run_example.py"
    if not quick_start_path.exists():
        raise FileNotFoundError(f"Missing VLAC-Cut quick_start script: {quick_start_path}")
    spec = importlib.util.spec_from_file_location("vlac_cut_quick_start", quick_start_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Failed to load {quick_start_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class VLACCutScorer:
    def __init__(
        self,
        *,
        model_path: Path,
        max_new_tokens: int,
        default_sample_hz: float,
    ) -> None:
        self._model_path = model_path.resolve()
        self._max_new_tokens = int(max_new_tokens)
        self._default_sample_hz = float(default_sample_hz)
        self._quick_start = _load_quick_start(self._model_path)
        infer_request, pt_engine, request_config = self._quick_start.load_swift_runtime()
        self._infer_request_cls = infer_request
        self._request_config_cls = request_config
        self._engine = pt_engine(
            str(self._model_path),
            model_type="qwen3_moe_vl",
            max_batch_size=1,
            device_map="auto",
        )

    def score_episode(self, payload: dict[str, Any]) -> dict[str, Any]:
        prompt = self._resolve_prompt(payload)
        frame_paths, timestamps_sec, input_frame_indices, video_stats, temp_dir = self._resolve_video_inputs(payload)
        try:
            request = self._infer_request_cls(
                messages=[
                    {
                        "role": "user",
                        "content": [
                            {"type": "video", "video": frame_paths},
                            {"type": "text", "text": prompt},
                        ],
                    }
                ]
            )
            response = self._engine.infer(
                [request],
                self._request_config_cls(
                    max_tokens=self._max_new_tokens,
                    temperature=0.0,
                    top_k=1,
                    top_p=1.0,
                ),
            )[0].choices[0].message.content
        finally:
            if temp_dir is not None:
                shutil.rmtree(temp_dir, ignore_errors=True)
        pred_times, pred_progress = self._quick_start.parse_point_blocks(response)
        return {
            "episode_id": payload.get("episode_id"),
            "robot_id": payload.get("robot_id"),
            "prompt": prompt,
            "response": response,
            "input_sample_hz": float(payload.get("sample_hz") or self._default_sample_hz),
            "input_frame_indices": input_frame_indices,
            "input_timestamps_sec": timestamps_sec,
            "input_frame_count": len(frame_paths),
            "decoded_video_stats": video_stats,
            "pred_curve_parse_ok": bool(pred_progress),
            "pred_curve_point_times_sec": pred_times,
            "pred_curve_point_progress": pred_progress,
        }

    def _resolve_prompt(self, payload: dict[str, Any]) -> str:
        prompt = payload.get("prompt")
        if prompt:
            return str(prompt).strip()
        task_instruction = payload.get("task_instruction")
        if not task_instruction:
            raise ValueError("score_episode requires task_instruction or prompt.")
        task_plan = payload.get("task_plan")
        return self._quick_start.build_chunk_all_prompt(str(task_instruction), str(task_plan) if task_plan else None)

    def _resolve_video_inputs(
        self,
        payload: dict[str, Any],
    ) -> tuple[list[str], list[float], list[int], dict[str, float], Path | None]:
        manifest_path = payload.get("manifest_path")
        if manifest_path:
            frame_paths, timestamps_sec, frame_indices, video_stats = self._load_manifest_frames(Path(str(manifest_path)))
            return frame_paths, timestamps_sec, frame_indices, video_stats, None

        video_path = payload.get("video_path")
        if not video_path:
            raise ValueError("score_episode requires manifest_path or video_path.")

        sample_hz = float(payload.get("sample_hz") or self._default_sample_hz)
        temp_dir = Path(tempfile.mkdtemp(prefix="vlac_cut_reward_frames_"))
        frame_paths, video_stats, frame_indices, timestamps_sec = self._quick_start.extract_sampled_frame_paths(
            Path(str(video_path)).resolve(),
            sample_hz,
            temp_dir=temp_dir,
        )
        return frame_paths, timestamps_sec, frame_indices, video_stats, temp_dir

    @staticmethod
    def _load_manifest_frames(manifest_path: Path) -> tuple[list[str], list[float], list[int], dict[str, float]]:
        manifest_path = manifest_path.resolve()
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        frames = manifest.get("frames", [])
        if not frames:
            raise ValueError(f"Manifest contains no frames: {manifest_path}")

        frame_rows = [frame for frame in frames if isinstance(frame, dict) and frame.get("path")]
        frame_rows.sort(key=lambda frame: (float(frame.get("timestamp_sec", 0.0)), int(frame.get("frame_index", 0))))
        frame_paths = []
        timestamps_sec = []
        frame_indices = []
        for idx, frame in enumerate(frame_rows):
            frame_path = Path(str(frame["path"]))
            if not frame_path.is_absolute():
                frame_path = manifest_path.parent / frame_path
            frame_paths.append(str(frame_path.resolve()))
            timestamps_sec.append(float(frame["timestamp_sec"]))
            frame_indices.append(int(frame.get("frame_index", idx)))
        duration = timestamps_sec[-1] if timestamps_sec else 0.0
        video_stats = {
            "decoded_frame_count": float(len(frame_paths)),
            "decoded_avg_fps": float(manifest.get("sample_hz", 0.0) or 0.0),
            "decoded_duration_sec": float(duration),
        }
        return frame_paths, timestamps_sec, frame_indices, video_stats


def _write_json(handler: BaseHTTPRequestHandler, status: int, payload: dict[str, Any]) -> None:
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    handler.send_response(status)
    handler.send_header("Content-Type", "application/json; charset=utf-8")
    handler.send_header("Content-Length", str(len(data)))
    handler.end_headers()
    handler.wfile.write(data)


def make_handler(scorer: VLACCutScorer) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            if self.path == "/health":
                _write_json(self, 200, {"ok": True, "result": {"status": "ok"}})
                return
            _write_json(self, 404, {"ok": False, "error": f"Unknown path: {self.path}"})

        def do_POST(self) -> None:
            if self.path != "/score_episode":
                _write_json(self, 404, {"ok": False, "error": f"Unknown path: {self.path}"})
                return
            try:
                content_length = int(self.headers.get("Content-Length", "0"))
                payload = json.loads(self.rfile.read(content_length).decode("utf-8"))
                if not isinstance(payload, dict):
                    raise ValueError("Request body must be a JSON object.")
                result = scorer.score_episode(payload)
                _write_json(self, 200, {"ok": True, "result": result})
            except Exception as exc:  # noqa: BLE001 - service should return errors as JSON.
                LOGGER.exception("score_episode failed")
                _write_json(self, 500, {"ok": False, "error": str(exc)})

        def log_message(self, fmt: str, *args: Any) -> None:
            LOGGER.info("%s - %s", self.address_string(), fmt % args)

    return Handler


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="VLAC-Cut HTTP reward server")
    parser.add_argument("--model-path", type=Path, default=Path("/path/to/VLAC-Cut"))
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8095)
    parser.add_argument("--sample-hz", type=float, default=2.0)
    parser.add_argument("--max-new-tokens", type=int, default=1024)
    parser.add_argument("--log-level", default="INFO")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    logging.basicConfig(
        level=getattr(logging, args.log_level.upper(), logging.INFO),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    scorer = VLACCutScorer(
        model_path=args.model_path,
        max_new_tokens=args.max_new_tokens,
        default_sample_hz=args.sample_hz,
    )
    server = HTTPServer((args.host, args.port), make_handler(scorer))
    LOGGER.info("VLAC-Cut reward server listening on http://%s:%s", args.host, args.port)
    server.serve_forever()


if __name__ == "__main__":
    main()

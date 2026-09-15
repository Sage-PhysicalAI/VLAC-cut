"""Durable human success/failure labels for ARX rollout episodes."""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass
from pathlib import Path

from episode_artifacts import episode_stem, operator_label_output_dir


@dataclass(frozen=True)
class OperatorLabel:
    episode_id: int
    instruction: str
    success: bool
    end_reason: str
    label_value: str
    finalize_reason: str
    path: str


@dataclass
class PendingEpisodeFinalize:
    """Frozen identity and progress for one episode awaiting publication."""

    episode_id: int
    reason: str
    requires_label: bool
    instruction: str
    home_completed: bool = False
    human_success: bool | None = None
    end_reason: str | None = None
    label_path: str | None = None


class OperatorLabelStore:
    """Publish an immutable recovery label before the service accepts input."""

    SCHEMA = "arx_operator_episode_label_v1"

    def __init__(self, *, robot_id: str, oopsie_output_dir: str) -> None:
        self.robot_id = str(robot_id)
        self.output_dir = operator_label_output_dir(oopsie_output_dir)

    def persist(
        self,
        *,
        episode_id: int,
        instruction: str,
        success: bool,
        end_reason: str,
        label_value: str,
        finalize_reason: str,
    ) -> OperatorLabel:
        resolved_episode_id = int(episode_id)
        stem = episode_stem(self.robot_id, resolved_episode_id)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        label_path = self.output_dir / f"{stem}.label.json"
        temporary_path = self.output_dir / f".{stem}.label.json.tmp"
        payload = {
            "schema": self.SCHEMA,
            "episode_id": resolved_episode_id,
            "oopsie_episode_id": stem,
            "robot_id": self.robot_id,
            "instruction": str(instruction),
            "human_label": int(bool(success)),
            "human_success": bool(success),
            "episode_end_reason": str(end_reason),
            "finalize_reason": str(finalize_reason),
            "label_value": str(label_value),
            "source": "human",
            "labeled_at_unix_sec": float(time.time()),
        }

        if label_path.exists():
            self._require_same_label(label_path, payload)
        else:
            self._publish_atomic(temporary_path, label_path, payload)

        return OperatorLabel(
            episode_id=resolved_episode_id,
            instruction=str(instruction),
            success=bool(success),
            end_reason=str(end_reason),
            label_value=str(label_value),
            finalize_reason=str(finalize_reason),
            path=str(label_path.resolve()),
        )

    @staticmethod
    def _require_same_label(label_path: Path, expected: dict[str, object]) -> None:
        try:
            existing = json.loads(label_path.read_text(encoding="utf-8"))
        except Exception as exc:
            raise RuntimeError(
                f"Existing operator label cannot be read safely: {label_path}: {exc}"
            ) from exc
        identity_keys = (
            "schema",
            "episode_id",
            "oopsie_episode_id",
            "robot_id",
            "instruction",
            "human_label",
            "human_success",
            "episode_end_reason",
            "finalize_reason",
            "label_value",
            "source",
        )
        if any(existing.get(key) != expected[key] for key in identity_keys):
            raise RuntimeError(
                f"Refusing to overwrite conflicting operator label: {label_path}"
            )

    def _publish_atomic(
        self,
        temporary_path: Path,
        label_path: Path,
        payload: dict[str, object],
    ) -> None:
        try:
            with temporary_path.open("w", encoding="utf-8") as stream:
                json.dump(payload, stream, ensure_ascii=False, indent=2)
                stream.write("\n")
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary_path, label_path)
            directory_fd = os.open(
                self.output_dir,
                os.O_RDONLY | getattr(os, "O_DIRECTORY", 0),
            )
            try:
                os.fsync(directory_fd)
            finally:
                os.close(directory_fd)
        except Exception as exc:
            temporary_path.unlink(missing_ok=True)
            raise RuntimeError(
                f"Failed to persist operator label for episode "
                f"{payload['episode_id']}: {exc}"
            ) from exc

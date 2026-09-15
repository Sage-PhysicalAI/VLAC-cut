from __future__ import annotations

import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
from omegaconf import DictConfig, OmegaConf

from vlarlkit.data.rollout_dataset import RolloutEpisode
from vlarlkit.rewards.vlm_progress import (
    VLMProgressRewardClient,
    apply_vlm_progress_rewards,
)
from vlarlkit.utils.logging import get_logger


LABEL_FORMAT_VERSION = 2
SUPPORTED_LABEL_FORMAT_VERSIONS = {1, LABEL_FORMAT_VERSION}
_REWARD_COMPOSITIONS = {"vlac_only", "vlac_plus_terminal_success"}
logger = get_logger("vlarlkit.rollout_reward")


def _plain(value: Any) -> Any:
    if OmegaConf.is_config(value):
        return OmegaConf.to_container(value, resolve=True)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {str(key): _plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    return value


def _config_signature(value: Any) -> str:
    payload = json.dumps(_plain(value), sort_keys=True, ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _atomic_write_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
    os.close(fd)
    try:
        Path(tmp_path).write_text(
            json.dumps(_plain(value), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        os.replace(tmp_path, path)
    except BaseException:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
        raise


def _update_rollout_info(episode: RolloutEpisode, stats: dict[str, Any]) -> None:
    for key in ("vlm_episode_count", "vlm_reward_mean", "vlm_reward_std"):
        if key in stats:
            episode.rollout_info[key] = np.asarray(
                [float(stats[key])], dtype=np.float32
            )
    episode_returns = stats.get("episode_returns", {})
    if isinstance(episode_returns, dict) and episode_returns:
        returns = np.asarray(
            [
                float(episode_returns.get(str(index), episode_returns.get(index, 0.0)))
                for index in range(len(episode_returns))
            ],
            dtype=np.float32,
        )
        episode.rollout_info["return"] = returns
        episode_lens = np.asarray(
            episode.rollout_info.get("episode_len", np.ones_like(returns)),
            dtype=np.float32,
        )
        episode.rollout_info["reward"] = returns / np.maximum(episode_lens, 1.0)
    vlm_episode_returns = stats.get("vlm_episode_returns", {})
    if isinstance(vlm_episode_returns, dict) and vlm_episode_returns:
        episode.rollout_info["vlm_return_mean"] = np.asarray(
            [
                float(
                    vlm_episode_returns.get(
                        str(index), vlm_episode_returns.get(index, 0.0)
                    )
                )
                for index in range(len(vlm_episode_returns))
            ],
            dtype=np.float32,
        )
    success_bonus = stats.get("success_bonus_by_env", {})
    if isinstance(success_bonus, dict) and success_bonus:
        episode.rollout_info["success_bonus"] = np.asarray(
            [
                float(success_bonus.get(str(index), success_bonus.get(index, 0.0)))
                for index in range(len(success_bonus))
            ],
            dtype=np.float32,
        )


def _add_terminal_success_reward(
    episode: RolloutEpisode,
    stats: dict[str, Any],
    reward: float,
) -> dict[str, Any]:
    success_once = np.asarray(episode.rollout_info.get("success_once"))
    if success_once.dtype != np.bool_ or success_once.ndim != 1:
        raise ValueError(
            "vlac_plus_terminal_success requires one raw boolean success_once "
            "value per environment."
        )

    rewards = np.stack(episode.rollout_result.rewards)
    if rewards.ndim != 2 or rewards.shape[1] != len(success_once):
        raise ValueError(
            "Terminal success rewards require chunk-level rewards shaped "
            f"[steps, environments], got {rewards.shape} for "
            f"{len(success_once)} success values."
        )

    vlm_returns = rewards.sum(axis=0, dtype=np.float64)
    bonuses = success_once.astype(np.float64) * reward
    final_rewards = np.asarray(episode.rollout_result.rewards[-1]).copy()
    final_rewards += bonuses.astype(final_rewards.dtype, copy=False)
    episode.rollout_result.rewards[-1] = final_rewards

    combined_rewards = np.stack(episode.rollout_result.rewards)
    output = dict(stats)
    output.update(
        {
            "reward_composition": "vlac_plus_terminal_success",
            "terminal_success_reward": reward,
            "vlm_episode_returns": {
                str(index): float(value) for index, value in enumerate(vlm_returns)
            },
            "success_bonus_by_env": {
                str(index): float(value) for index, value in enumerate(bonuses)
            },
            "success_bonus_applied_count": int(success_once.sum()),
            "episode_returns": {
                str(index): float(value)
                for index, value in enumerate(combined_rewards.sum(axis=0))
            },
            "combined_reward_mean": float(combined_rewards.mean()),
        }
    )
    return output


def _apply_human_terminal_reward(episode: RolloutEpisode) -> None:
    human_labels = np.asarray(episode.rollout_info.get("human_label"))
    if (
        human_labels.ndim != 1
        or not np.issubdtype(human_labels.dtype, np.integer)
        or not np.isin(human_labels, (0, 1)).all()
    ):
        raise ValueError(
            "human_terminal reward requires one human_label value (0 or 1) "
            "per environment."
        )

    rewards = np.stack(episode.rollout_result.rewards)
    if rewards.ndim != 2 or rewards.shape[1] != len(human_labels):
        raise ValueError(
            "Human terminal rewards require chunk-level rewards shaped "
            f"[steps, environments], got {rewards.shape} for "
            f"{len(human_labels)} labels."
        )

    binary_rewards = np.zeros_like(rewards)
    successes = human_labels == 1
    binary_rewards[-1] = successes.astype(binary_rewards.dtype, copy=False)
    episode.rollout_result.rewards = [
        binary_rewards[index].copy() for index in range(len(binary_rewards))
    ]

    returns = successes.astype(np.float32)
    episode_lens = np.asarray(
        episode.rollout_info.get("episode_len", np.ones_like(returns)),
        dtype=np.float32,
    )
    episode.rollout_info["return"] = returns
    episode.rollout_info["reward"] = returns / np.maximum(episode_lens, 1.0)
    episode.rollout_info["human_success"] = successes
    episode.rollout_info["success_once"] = successes


class RewardLabelStore:
    def __init__(self, root: str | Path, reward_config: Any) -> None:
        self.root = Path(root).resolve()
        self._reward_config = _plain(reward_config)
        self._signature = _config_signature(self._reward_config)
        self._manifest_path = self.root / "manifest.json"
        self._format_version = LABEL_FORMAT_VERSION
        self.root.mkdir(parents=True, exist_ok=True)
        self._validate_or_create_manifest()

    @property
    def signature(self) -> str:
        return self._signature

    def _validate_or_create_manifest(self) -> None:
        if self._manifest_path.exists():
            manifest = json.loads(self._manifest_path.read_text(encoding="utf-8"))
            format_version = int(manifest.get("format_version", -1))
            if format_version not in SUPPORTED_LABEL_FORMAT_VERSIONS:
                raise ValueError(f"Unsupported reward label format: {self.root}")
            if str(manifest.get("reward_config_signature")) != self._signature:
                raise ValueError(
                    f"Reward label config does not match existing labels at {self.root}."
                )
            self._format_version = format_version
            return
        _atomic_write_json(
            self._manifest_path,
            {
                "format_version": LABEL_FORMAT_VERSION,
                "reward_config_signature": self._signature,
                "reward_config": self._reward_config,
            },
        )

    def _label_paths(self, episode: RolloutEpisode) -> tuple[Path, Path]:
        directory = self.root / episode.dataset_id
        if self._format_version == 1:
            return (
                directory / f"{episode.episode_id}.npz",
                directory / f"{episode.episode_id}.json",
            )
        episode_dir = directory / episode.episode_id
        return episode_dir / "rewards.npz", episode_dir / "reward.json"

    def artifact_output(self, episode: RolloutEpisode) -> tuple[Path, str | None]:
        if self._format_version == 1:
            return self.root / "artifacts" / episode.dataset_id, None
        npz_path, _ = self._label_paths(episode)
        return npz_path.parent, "reward"

    def has(self, episode: RolloutEpisode) -> bool:
        npz_path, json_path = self._label_paths(episode)
        return npz_path.exists() and json_path.exists()

    def load(self, episode: RolloutEpisode) -> None:
        npz_path, json_path = self._label_paths(episode)
        metadata = json.loads(json_path.read_text(encoding="utf-8"))
        if metadata.get("dataset_id") != episode.dataset_id:
            raise ValueError(f"Reward dataset id mismatch for {npz_path}")
        if metadata.get("episode_id") != episode.episode_id:
            raise ValueError(f"Reward episode id mismatch for {npz_path}")
        if metadata.get("reward_config_signature") != self._signature:
            raise ValueError(f"Reward config mismatch for {npz_path}")

        data = np.load(npz_path, allow_pickle=False)
        rewards = np.asarray(data["rewards"])
        expected_shape = np.shape(np.stack(episode.rollout_result.rewards))
        if rewards.shape != expected_shape:
            raise ValueError(
                f"Reward shape mismatch for {npz_path}: "
                f"expected {expected_shape}, got {rewards.shape}"
            )
        episode.rollout_result.rewards = [rewards[index].copy() for index in range(len(rewards))]
        episode.reward_label_path = str(npz_path)
        _update_rollout_info(episode, metadata.get("stats", {}))

    def save(self, episode: RolloutEpisode, stats: dict[str, Any]) -> None:
        npz_path, json_path = self._label_paths(episode)
        npz_path.parent.mkdir(parents=True, exist_ok=True)
        rewards = np.stack(episode.rollout_result.rewards)
        fd, tmp_path = tempfile.mkstemp(dir=npz_path.parent, suffix=".npz")
        os.close(fd)
        try:
            np.savez(tmp_path, rewards=rewards)
            os.replace(tmp_path, npz_path)
        except BaseException:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)
            raise
        metadata = (
            json.loads(json_path.read_text(encoding="utf-8"))
            if json_path.exists()
            else {}
        )
        metadata.update(
            {
                "format_version": self._format_version,
                "dataset_id": episode.dataset_id,
                "episode_id": episode.episode_id,
                "reward_config_signature": self._signature,
                "num_chunk_steps": len(episode.rollout_result.rewards),
                "stored_rewards": rewards,
                "stats": stats,
            }
        )
        _atomic_write_json(json_path, metadata)
        episode.reward_label_path = str(npz_path)


class RolloutRewardResolver:
    def __init__(
        self,
        cfg: DictConfig,
        *,
        output_dir: str | Path,
        label_root: str | Path | None = None,
        compute_missing: bool = True,
    ) -> None:
        self._cfg = cfg
        self._output_dir = Path(output_dir)
        self._compute_missing = bool(compute_missing)
        self._reward_source = str(cfg.algorithm.get("reward_source", "env"))
        self._vlm_cfg = cfg.algorithm.get("vlm_reward", {})
        self._composition = str(self._vlm_cfg.get("composition", "vlac_only"))
        self._terminal_success_reward = float(
            self._vlm_cfg.get("terminal_success_reward", 0.0)
        )
        if self._composition not in _REWARD_COMPOSITIONS:
            raise ValueError(
                f"Unknown reward composition {self._composition!r}; expected one of "
                f"{sorted(_REWARD_COMPOSITIONS)}."
            )
        if not np.isfinite(self._terminal_success_reward):
            raise ValueError("terminal_success_reward must be finite.")
        if self._composition == "vlac_only" and self._terminal_success_reward != 0.0:
            raise ValueError(
                "terminal_success_reward must be 0 when composition is vlac_only."
            )
        if (
            self._composition == "vlac_plus_terminal_success"
            and self._terminal_success_reward <= 0.0
        ):
            raise ValueError(
                "terminal_success_reward must be positive when terminal success "
                "composition is enabled."
            )
        self._client: VLMProgressRewardClient | None = None
        self._label_store = (
            RewardLabelStore(label_root, self._vlm_cfg)
            if label_root is not None and self._reward_source == "vlm_progress"
            else None
        )

    @property
    def label_signature(self) -> str | None:
        return self._label_store.signature if self._label_store is not None else None

    def resolve(self, episode: RolloutEpisode) -> bool:
        if self._reward_source == "human_terminal":
            _apply_human_terminal_reward(episode)
            return True
        if self._reward_source != "vlm_progress":
            return True
        if self._label_store is not None and self._label_store.has(episode):
            self._label_store.load(episode)
            return True
        if not self._compute_missing:
            raise FileNotFoundError(
                f"Reward label is missing for {episode.dataset_id}/{episode.episode_id}"
            )

        on_failure = str(self._vlm_cfg.get("on_failure", "drop_episode"))
        try:
            stats = self._apply_vlm_reward(episode)
            if self._composition == "vlac_plus_terminal_success":
                stats = _add_terminal_success_reward(
                    episode,
                    stats,
                    self._terminal_success_reward,
                )
        except Exception:
            if on_failure == "drop_episode":
                logger.exception(
                    "Reward failed for %s/%s; leaving the episode pending",
                    episode.dataset_id,
                    episode.episode_id,
                )
                return False
            raise
        if self._label_store is not None:
            self._label_store.save(episode, stats)
        _update_rollout_info(episode, stats)
        return True

    def _get_client(self) -> VLMProgressRewardClient:
        if self._client is None:
            self._client = VLMProgressRewardClient(
                server_url=self._vlm_cfg.get("server_url", None),
                timeout_sec=float(self._vlm_cfg.get("timeout_sec", 1800.0)),
                mock_jsonl_path=self._vlm_cfg.get("mock_jsonl_path", None),
            )
        return self._client

    def _apply_vlm_reward(self, episode: RolloutEpisode) -> dict[str, Any]:
        render_output_dir = self._vlm_cfg.get("render_output_dir", None)
        artifact_basename = None
        if render_output_dir is None and self._label_store is not None:
            artifact_dir, artifact_basename = self._label_store.artifact_output(episode)
            render_output_dir = str(artifact_dir)
        if (
            render_output_dir is None
            and bool(self._vlm_cfg.get("render_reward_video", False))
        ):
            render_output_dir = str(self._output_dir / "vlm_reward_videos")
        frame_output_dir = self._vlm_cfg.get("frame_output_dir", None)
        if frame_output_dir is None:
            if artifact_basename is not None and render_output_dir is not None:
                frame_output_dir = str(Path(render_output_dir) / "frames")
            else:
                frame_output_dir = str(self._output_dir / "vlm_reward_frames")

        stats = apply_vlm_progress_rewards(
            episode.rollout_result,
            self._get_client(),
            reward_mode=str(self._vlm_cfg.get("reward_mode", "potential")),
            beta=float(self._vlm_cfg.get("beta", 1.0)),
            gamma_chunk=float(
                self._vlm_cfg.get("gamma_chunk", self._cfg.algorithm.get("gamma", 0.99))
            ),
            progress_scale=float(self._vlm_cfg.get("progress_scale", 0.01)),
            prompt=self._vlm_cfg.get("prompt", None),
            task_instruction=self._vlm_cfg.get("task_instruction", None),
            task_plan=self._vlm_cfg.get("task_plan", None),
            model_path=self._vlm_cfg.get("model_path", None),
            frame_output_dir=frame_output_dir,
            use_rollout_obs_fallback=bool(
                self._vlm_cfg.get("use_rollout_obs_fallback", True)
            ),
            render_output_dir=render_output_dir,
            render_reward_video=bool(
                self._vlm_cfg.get("render_reward_video", False)
            ),
            render_fps=(
                float(self._vlm_cfg.get("render_fps"))
                if self._vlm_cfg.get("render_fps", None) is not None
                else None
            ),
            render_max_frames=int(self._vlm_cfg.get("render_max_frames", 0)),
            artifact_basename=artifact_basename,
        )
        return _plain(stats)

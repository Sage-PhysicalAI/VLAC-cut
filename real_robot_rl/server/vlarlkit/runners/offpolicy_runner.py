import gc
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.distributed as dist
from omegaconf import DictConfig, OmegaConf

from vlarlkit.data.rollout_dataset import RolloutEpisode, iter_rollout_episodes
from vlarlkit.data.replay_buffer import ReplayBuffer
from vlarlkit.data.io_struct import RolloutResult
from vlarlkit.rewards.rollout_reward import RolloutRewardResolver
from vlarlkit.rollouts.async_collector import AsyncRolloutCollector
from vlarlkit.rollouts.rollout import Rollout
from vlarlkit.utils.video_logging import build_eval_video_log
from vlarlkit.utils.checkpoint import save_checkpoint
from vlarlkit.utils.experiment_paths import (
    resolve_reward_label_root,
    resolve_rollout_archive_dir,
)
from vlarlkit.utils.fsdp_utils import allreduce_mean, allreduce_mean_std
from vlarlkit.utils.logging import get_logger

logger = get_logger("vlarlkit.runner")

class OffPolicyRunner:
    """Off-policy trainer for dataset-prefilled and live rollout data."""

    def __init__(
        self,
        cfg: DictConfig,
        policy: Any,
        train_rollout_worker: Rollout | None = None,
        rollout_collector: AsyncRolloutCollector | None = None,
        eval_rollout_worker: Rollout | None = None,
        replay_buffer: ReplayBuffer | None = None,
        metric_logger: Any = None,
        output_dir: str = "",
    ) -> None:
        self.cfg = cfg
        self.policy = policy
        self.train_rollout_worker = train_rollout_worker
        self._rollout_collector = rollout_collector
        self.eval_rollout_worker = eval_rollout_worker
        self.replay_buffer = replay_buffer
        self.metric_logger = metric_logger
        self._output_dir = output_dir
        self._replay_schema: dict[str, tuple[tuple[int, ...], str]] | None = None

        self.rank = dist.get_rank()
        self.world_size = dist.get_world_size()
        self.device = torch.device(f"cuda:{self.rank}")

        is_real_arx = str(cfg.env.train.get("env_type", "")) == "vlac_arx_singlearm"
        uses_vlm_reward = (
            str(cfg.algorithm.get("reward_source", "env")) == "vlm_progress"
        )
        use_artifact_defaults = is_real_arx or uses_vlm_reward
        archive_path = resolve_rollout_archive_dir(
            cfg.runner,
            collection_only=False,
            legacy_output_dir=output_dir,
            use_legacy_default=use_artifact_defaults,
        )
        archive_dir = str(archive_path) if archive_path is not None else None
        if archive_dir is not None and self.world_size > 1:
            archive_dir = str(Path(archive_dir) / f"rank-{self.rank:03d}")
        label_path = resolve_reward_label_root(
            cfg.runner,
            legacy_output_dir=output_dir,
            use_legacy_default=use_artifact_defaults,
        )
        label_root = str(label_path) if label_path is not None else None
        self._archive_dir = str(archive_dir) if archive_dir is not None else None
        eval_cfg = cfg.env.get("eval", {})
        self._evaluation_summary = {
            "seed": int(cfg.runner.seed),
            "policy_mode": (
                "eval (deterministic residual-latent actor mean through flow policy)"
            ),
            "eval_seed": int(eval_cfg.get("seed", cfg.runner.seed)),
            "reset_seed_cycle": int(eval_cfg.get("reset_seed_cycle", 0)),
            "wandb": None,
            "initial": None,
            "final": None,
        }
        self._reward_resolver = RolloutRewardResolver(
            cfg,
            output_dir=output_dir,
            label_root=label_root,
            compute_missing=bool(cfg.runner.get("compute_missing_rewards", True)),
        )
        if self._rollout_collector is None and train_rollout_worker is not None:
            archive_metadata = {
                "model": OmegaConf.to_container(cfg.model, resolve=True),
                "seed": int(cfg.runner.seed),
            }
            self._rollout_collector = AsyncRolloutCollector(
                train_rollout_worker,
                reward_resolver=self._reward_resolver,
                queue_size=int(cfg.algorithm.get("queue_size", 4)),
                archive_dir=archive_dir,
                rank=self.rank,
                archive_metadata=archive_metadata,
                policy_update_step=int(getattr(policy, "update_step", 0)),
                prefetch_rollouts=bool(
                    cfg.runner.get("prefetch_rollouts", True)
                ),
            )

    def _add_episode_to_replay(
        self,
        episode: RolloutEpisode,
        *,
        require_capacity: bool,
    ) -> int:
        algorithm_cfg = self.cfg.get("algorithm", {})
        raw_n_step = algorithm_cfg.get("n_step", 1)
        n_step = int(raw_n_step)
        if isinstance(raw_n_step, bool) or float(raw_n_step) != n_step or n_step < 1:
            raise ValueError(
                f"algorithm.n_step must be a positive integer, got {raw_n_step}."
            )
        gamma = float(algorithm_cfg.get("gamma", 0.99))
        episode_len = len(episode.rollout_result.rewards)
        if episode_len == 0:
            raise ValueError(
                f"Cannot add empty rollout {episode.dataset_id}/{episode.episode_id} to replay."
            )
        transitions = episode.rollout_result.get_batch(
            compute_loss_masks=True,
            episode_len=episode_len,
            n_step=n_step,
            gamma=gamma,
        )
        replay_data = self.policy.process_batch_for_replay(transitions)
        schema = {
            key: (tuple(value.shape[1:]), str(value.dtype))
            for key, value in replay_data.items()
        }
        if self._replay_schema is None:
            self._replay_schema = schema
        elif schema != self._replay_schema:
            raise ValueError(
                f"Incompatible replay schema for {episode.dataset_id}/{episode.episode_id}: "
                f"expected {self._replay_schema}, got {schema}."
            )
        new_samples = int(next(iter(replay_data.values())).shape[0])
        if require_capacity and len(self.replay_buffer) + new_samples > self.replay_buffer.capacity:
            raise ValueError(
                "Replay buffer is too small for fixed dataset prefill: "
                f"capacity={self.replay_buffer.capacity}, current={len(self.replay_buffer)}, "
                f"new={new_samples}."
            )
        self.replay_buffer.add(replay_data)
        return new_samples

    def _prefill_replay_buffer(self) -> int:
        dataset_paths = list(self.cfg.runner.get("prefill_dataset_paths", []))
        if not dataset_paths:
            return 0
        reward_label_roots = list(
            self.cfg.runner.get("prefill_reward_label_roots", [])
        )
        if reward_label_roots and len(reward_label_roots) != len(dataset_paths):
            raise ValueError(
                "runner.prefill_reward_label_roots must be empty or have one "
                "entry per runner.prefill_dataset_paths entry"
            )
        if len(self.replay_buffer) > 0:
            if self.rank == 0:
                logger.info("Skipping dataset prefill because replay buffer was restored")
            return 0

        total_samples = 0
        total_episodes = 0
        if not reward_label_roots:
            reward_resolvers = [self._reward_resolver] * len(dataset_paths)
        else:
            reward_resolvers = []
            for label_root in reward_label_roots:
                label_path = Path(str(label_root)).resolve()
                if not (label_path / "manifest.json").is_file():
                    raise FileNotFoundError(
                        f"Missing prefill reward manifest: {label_path / 'manifest.json'}"
                    )
                reward_resolvers.append(
                    RolloutRewardResolver(
                        self.cfg,
                        output_dir=self._output_dir,
                        label_root=label_path,
                        compute_missing=False,
                    )
                )

        for dataset_path, reward_resolver in zip(
            dataset_paths,
            reward_resolvers,
            strict=True,
        ):
            for episode in iter_rollout_episodes(
                [dataset_path],
                rank=self.rank,
                world_size=self.world_size,
            ):
                if not reward_resolver.resolve(episode):
                    continue
                total_samples += self._add_episode_to_replay(
                    episode,
                    require_capacity=True,
                )
                total_episodes += 1
        if self.rank == 0:
            logger.info(
                "Prefilled replay buffer from %d local episodes (%d transitions)",
                total_episodes,
                total_samples,
            )
        return total_samples

    def _batch_size(self) -> int:
        global_bs = self.cfg.algorithm.get("global_batch_size", None)
        if global_bs is not None:
            return int(global_bs) // self.world_size
        return int(self.cfg.algorithm.get("minibatch_size", 256))

    def _run_update_steps(
        self,
        num_updates: int,
        batch_size: int,
    ) -> dict[str, float]:
        if num_updates <= 0:
            return {}
        if not self.replay_buffer.ready(batch_size):
            raise ValueError(
                f"Replay buffer has {len(self.replay_buffer)} transitions, "
                f"but batch_size={batch_size}."
            )
        all_metrics = []
        for _ in range(num_updates):
            batch = self.replay_buffer.sample(batch_size)
            all_metrics.append(self.policy.run_update(batch))
        train_metrics = {}
        for key in set().union(*all_metrics):
            values = [metrics[key] for metrics in all_metrics if key in metrics]
            train_metrics[key] = sum(values) / len(values)
        return allreduce_mean(train_metrics, self.device)

    def _sync_rollout_actor(self) -> None:
        if self._rollout_collector is None:
            return
        self._rollout_collector.sync_actor(
            self.policy.get_model(),
            policy_update_step=int(getattr(self.policy, "update_step", 0)),
        )
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def _save_checkpoint(self, epoch: int) -> None:
        wandb_run_id = getattr(getattr(self.metric_logger, "run", None), "id", None)
        replay_buffer = (
            self.replay_buffer
            if bool(self.cfg.runner.get("save_replay_buffer", True))
            else None
        )
        save_checkpoint(
            output_dir=self._output_dir,
            policy=self.policy,
            epoch=epoch,
            wandb_run_id=wandb_run_id,
            replay_buffer=replay_buffer,
            rank=self.rank,
            metadata={
                "prefill_dataset_paths": list(
                    self.cfg.runner.get("prefill_dataset_paths", [])
                ),
                "prefill_reward_label_roots": list(
                    self.cfg.runner.get("prefill_reward_label_roots", [])
                ),
                "reward_label_signature": self._reward_resolver.label_signature,
                "rollout_archive_dir": self._archive_dir,
                "initial_update_steps": int(
                    self.cfg.runner.get("initial_update_steps", 0)
                ),
                "replay_n_step": int(self.cfg.algorithm.get("n_step", 1)),
                "replay_gamma": float(self.cfg.algorithm.get("gamma", 0.99)),
            },
        )
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def _record_evaluation_summary(
        self,
        phase: str,
        *,
        epoch: int,
        rollout_epochs: int,
        metrics: dict[str, Any],
    ) -> None:
        if self.rank != 0:
            return
        wandb_run = getattr(self.metric_logger, "run", None)
        if wandb_run is not None:
            self._evaluation_summary["wandb"] = {
                key: str(value)
                for key in ("id", "entity", "project", "name", "url")
                if (value := getattr(wandb_run, key, None)) is not None
            }
        self._evaluation_summary[phase] = {
            "epoch": int(epoch),
            "episodes": int(rollout_epochs) * self.world_size,
            "metrics": {
                key: float(value)
                for key, value in metrics.items()
                if isinstance(value, (int, float, np.number))
            },
        }
        output_path = Path(self._output_dir) / "evaluation_summary.json"
        output_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = output_path.with_suffix(".json.tmp")
        tmp_path.write_text(json.dumps(self._evaluation_summary, indent=2))
        tmp_path.replace(output_path)

    # ------------------------------------------------------------------
    # Main loop
    # ------------------------------------------------------------------

    def _is_warmup_ready(self, warmup_steps: int) -> bool:
        """Check if all ranks' replay buffers have enough warmup data."""
        local_ready = torch.tensor(
            1 if self.replay_buffer.ready(warmup_steps) else 0,
            device=self.device,
        )
        dist.all_reduce(local_ready, op=dist.ReduceOp.MIN)
        return local_ready.item() == 1

    def run(self, start_epoch: int = 0) -> None:
        """Prefill replay, optionally update, then continue live rollout training."""
        max_epochs = int(self.cfg.runner.get("max_epochs", 1000))
        eval_interval = int(self.cfg.runner.get("eval_interval", 0))
        final_eval_rollout_epochs = int(
            self.cfg.runner.get("final_eval_rollout_epochs", 0)
        )
        if final_eval_rollout_epochs < 0:
            raise ValueError("runner.final_eval_rollout_epochs must be non-negative")
        save_interval = int(self.cfg.runner.get("save_interval", 0))
        utd_ratio = float(self.cfg.algorithm.get("utd_ratio", 1.0))

        batch_size = self._batch_size()

        # Warmup: global warmup steps divided across ranks
        global_warmup = int(self.cfg.algorithm.get("global_warmup_steps", 0))
        warmup_steps = max(1, global_warmup // self.world_size)

        self._prefill_replay_buffer()
        if bool(self.cfg.runner.get("eval_at_start", False)):
            initial_eval_rollout_epochs = int(
                self.cfg.runner.get(
                    "initial_eval_rollout_epochs",
                    self.cfg.algorithm.get("eval_rollout_epochs", 1),
                )
            )
            if initial_eval_rollout_epochs <= 0:
                raise ValueError(
                    "runner.initial_eval_rollout_epochs must be positive"
                )
            initial_eval_metrics = self._run_evaluate(
                start_epoch,
                rollout_epochs=initial_eval_rollout_epochs,
            )
            if self.rank == 0 and initial_eval_metrics is not None:
                initial_success = initial_eval_metrics.get("eval/success_rate_mean")
                if initial_success is not None:
                    initial_eval_metrics["eval/initial_success_rate_mean"] = initial_success
                self._record_evaluation_summary(
                    "initial",
                    epoch=start_epoch,
                    rollout_epochs=initial_eval_rollout_epochs,
                    metrics=initial_eval_metrics,
                )
                if self.metric_logger is not None:
                    self.metric_logger.log(initial_eval_metrics, step=start_epoch)

        initial_update_steps = int(self.cfg.runner.get("initial_update_steps", 0))
        resumed = self.cfg.runner.get("resume_from", None) is not None
        last_saved_epoch: int | None = None
        if initial_update_steps > 0 and not resumed:
            if not self._is_warmup_ready(warmup_steps):
                raise ValueError(
                    "Replay buffer does not satisfy global_warmup_steps before "
                    "initial updates."
                )
            initial_start = time.time()
            initial_metrics = self._run_update_steps(initial_update_steps, batch_size)
            self._sync_rollout_actor()
            if self.rank == 0:
                logger.info(
                    "Initial replay update finished: %d updates in %.2fs, metrics=%s",
                    initial_update_steps,
                    time.time() - initial_start,
                    initial_metrics,
                )
                if self.metric_logger is not None:
                    self.metric_logger.log(
                        {f"initial/{key}": value for key, value in initial_metrics.items()},
                        step=start_epoch,
                    )
            self._save_checkpoint(start_epoch)
            last_saved_epoch = start_epoch

        rollout_enabled = bool(self.cfg.runner.get("rollout_enabled", True))
        if not rollout_enabled:
            if last_saved_epoch != start_epoch:
                self._save_checkpoint(start_epoch)
            if self.rank == 0 and self.metric_logger is not None:
                self.metric_logger.finish()
            return
        if self._rollout_collector is None:
            raise ValueError("rollout_enabled=true requires a rollout collector")
        raw_max_rollouts = self.cfg.runner.get("max_rollouts", None)
        max_rollouts = None
        if raw_max_rollouts is not None:
            max_rollouts = int(raw_max_rollouts)
            if (
                isinstance(raw_max_rollouts, bool)
                or float(raw_max_rollouts) != max_rollouts
                or max_rollouts <= 0
            ):
                raise ValueError("runner.max_rollouts must be a positive integer or null")
        # Warmup episodes add replay data without advancing the training epoch, so
        # max_rollouts is an independent cap on actually collected episodes.
        self._rollout_collector.start(max_episodes=max_rollouts)

        if self.rank == 0:
            logger.info(
                "Off-policy training started (max_epochs=%d, utd_ratio=%.6f, "
                "batch_size=%d, warmup_steps=%d per rank, max_rollouts=%s)",
                max_epochs, utd_ratio, batch_size, warmup_steps, max_rollouts,
            )

        start_time = time.time()
        epoch = start_epoch
        warmed_up = self._is_warmup_ready(warmup_steps)

        try:
            while epoch < max_epochs:
                episode = self._rollout_collector.get()
                if episode is None:
                    break

                new_samples = self._add_episode_to_replay(
                    episode,
                    require_capacity=False,
                )
                rollout_stats = self._compute_rollout_info_stats(episode.rollout_info)

                if not warmed_up:
                    if not self._is_warmup_ready(warmup_steps):
                        if self.rank == 0:
                            logger.info(
                                "Warming up replay buffer... (%d/%d per rank)",
                                len(self.replay_buffer), warmup_steps,
                            )
                        self._rollout_collector.request_next()
                        continue
                    warmed_up = True
                    if self.rank == 0:
                        logger.info("All ranks warmed up, starting training")

                num_updates = (
                    max(1, int(utd_ratio * new_samples * self.world_size))
                    if utd_ratio > 0
                    else 0
                )
                num_updates_t = torch.tensor([num_updates], device=self.device)
                dist.all_reduce(num_updates_t, op=dist.ReduceOp.MAX)
                num_updates = int(num_updates_t.item())
                update_start = time.time()
                train_metrics = self._run_update_steps(num_updates, batch_size)
                update_end = time.time()

                if num_updates > 0:
                    self._sync_rollout_actor()

                epoch += 1
                epoch_log: dict[str, Any] = {}
                if self.rank == 0:
                    epoch_log.update({f"train/{k}": v for k, v in train_metrics.items()})
                    epoch_log.update({f"rollout/{k}": v for k, v in rollout_stats.items()})
                    rollout_metrics_str = ", ".join(
                        f"{k}={v:.4f}" for k, v in rollout_stats.items()
                    )
                    train_metrics_str = ", ".join(
                        f"{k}={v:.4f}" for k, v in train_metrics.items()
                    )
                    logger.info(
                        "Epoch %d/%d - Rollout: %s, Train: %s (%d updates, %.2fs)",
                        epoch,
                        max_epochs,
                        rollout_metrics_str,
                        train_metrics_str,
                        num_updates,
                        update_end - update_start,
                    )

                if eval_interval > 0 and epoch % eval_interval == 0:
                    is_final_eval = epoch == max_epochs and final_eval_rollout_epochs > 0
                    eval_metrics = self._run_evaluate(
                        epoch,
                        rollout_epochs=(
                            final_eval_rollout_epochs if is_final_eval else None
                        ),
                    )
                    if self.rank == 0 and eval_metrics is not None:
                        epoch_log.update(eval_metrics)
                        if is_final_eval:
                            epoch_log.update(
                                {
                                    key.replace("eval/", "final_eval/", 1): value
                                    for key, value in eval_metrics.items()
                                    if key.startswith("eval/")
                                }
                            )
                            self._record_evaluation_summary(
                                "final",
                                epoch=epoch,
                                rollout_epochs=final_eval_rollout_epochs,
                                metrics=eval_metrics,
                            )

                if self.rank == 0 and self.metric_logger is not None:
                    self.metric_logger.log(epoch_log, step=epoch)

                if save_interval > 0 and epoch % save_interval == 0:
                    self._save_checkpoint(epoch)
                    last_saved_epoch = epoch

                dist.barrier()
                if epoch < max_epochs:
                    self._rollout_collector.request_next()
        finally:
            self._rollout_collector.close()

        if last_saved_epoch != epoch:
            self._save_checkpoint(epoch)

        total_time = time.time() - start_time
        if self.rank == 0:
            logger.info("Training completed in %.2fs (%d epochs)", total_time, epoch)
            if self.metric_logger is not None:
                self.metric_logger.finish()

    def _compute_rollout_info_stats(
        self,
        rollout_infos: dict[str, np.ndarray],
    ) -> dict[str, float]:
        metrics: dict[str, np.ndarray] = {}
        if "success_once" in rollout_infos:
            successes = rollout_infos["success_once"].astype(float)
            metrics["success_rate"] = successes
            metrics["env_success"] = successes
            metrics["env_failure"] = 1.0 - successes
        for key in (
            "return",
            "reward",
            "episode_len",
            "vlm_episode_count",
            "vlm_reward_mean",
            "vlm_reward_std",
            "vlm_return_mean",
            "success_bonus",
        ):
            if key in rollout_infos:
                metrics[key] = rollout_infos[key].astype(float)

        if not metrics:
            return {}

        stats = allreduce_mean_std(metrics, self.device)
        output = {}
        for key, value in stats.items():
            if key in {"success_rate", "env_success", "env_failure"}:
                metric_name = key
            elif key.startswith("vlm_"):
                metric_name = key
            else:
                metric_name = f"{key}_mean"
            output[metric_name] = float(value[0])
        return output

    def _run_evaluate(
        self,
        epoch: int = 0,
        *,
        rollout_epochs: int | None = None,
    ) -> dict[str, Any] | None:
        """Run eval on all ranks and all-reduce results."""
        if self.eval_rollout_worker is None:
            return None

        save_video = bool(self.cfg.runner.get("save_video", False))
        save_video = save_video and self.rank == 0 and self.metric_logger is not None
        if save_video:
            if self.eval_rollout_worker.rollout_result is None:
                self.eval_rollout_worker.rollout_result = RolloutResult()

        self.eval_rollout_worker.init_rollout()
        if rollout_epochs is None:
            rollout_epochs = int(self.cfg.algorithm.eval_rollout_epochs)
        rollout_infos = self.eval_rollout_worker.run_rollout(rollout_epochs)

        reduce_inputs = {}
        if "success_once" in rollout_infos:
            reduce_inputs["success"] = rollout_infos["success_once"].astype(float)
        if "episode_len" in rollout_infos:
            reduce_inputs["episode_len"] = rollout_infos["episode_len"].astype(float)
        for key in ("return", "reward"):
            if key in rollout_infos:
                reduce_inputs[key] = rollout_infos[key].astype(float)
        stats = allreduce_mean_std(reduce_inputs, self.device) if reduce_inputs else {}

        # Gather per-task stats across all ranks
        task_ids = rollout_infos.get("task_id")
        per_task_metrics = self._gather_per_task_stats(
            rollout_infos["success_once"], task_ids,
        ) if task_ids is not None and "success_once" in rollout_infos else None

        if self.rank == 0:
            eval_metrics = {}
            if "success" in stats:
                eval_metrics["eval/success_rate_mean"] = stats["success"][0]
                eval_metrics["eval/success_rate_std"] = stats["success"][1]
            if "episode_len" in stats:
                eval_metrics["eval/episode_length_mean"] = stats["episode_len"][0]
                eval_metrics["eval/episode_length_std"] = stats["episode_len"][1]
            for key in ("return", "reward"):
                if key in stats:
                    eval_metrics[f"eval/{key}_mean"] = stats[key][0]
                    eval_metrics[f"eval/{key}_std"] = stats[key][1]
            eval_metrics_str = ", ".join(
                f"{k}={v:.4f}" for k, v in eval_metrics.items()
            )
            logger.info("Eval metrics: %s", eval_metrics_str)

            if per_task_metrics is not None:
                lines = ["Per-task eval results:"]
                for tid in sorted(per_task_metrics.keys()):
                    sr, count = per_task_metrics[tid]
                    lines.append(f"  task {tid}: success_rate={sr:.4f}, n={count}")
                    eval_metrics[f"eval/task_{tid}_success_rate"] = sr
                logger.info("\n".join(lines))

            if save_video:
                success_once = rollout_infos.get("success_once")
                if success_once is None:
                    num_episodes = len(rollout_infos.get("episode_len", []))
                    success_once = np.zeros(num_episodes, dtype=bool)
                eval_metrics.update(
                    build_eval_video_log(
                        self.metric_logger,
                        self.eval_rollout_worker.rollout_result,
                        success_once=success_once,
                        rollout_epochs=int(self.cfg.algorithm.eval_rollout_epochs),
                        fps=int(self.cfg.runner.get("eval_video_fps", 10)),
                    )
                )

            return eval_metrics

        return None

    def _gather_per_task_stats(
        self,
        success: np.ndarray,
        task_ids: np.ndarray,
    ) -> dict[int, tuple[float, int]] | None:
        """Gather success/task_id from all ranks and compute per-task success rate.

        Returns:
            On rank 0: dict mapping task_id -> (success_rate, count).
            On other ranks: None.
        """
        local_success = torch.from_numpy(success.astype(np.float32)).to(self.device)
        local_task_ids = torch.from_numpy(task_ids.astype(np.int64)).to(self.device)

        gathered_success = [torch.zeros_like(local_success) for _ in range(self.world_size)]
        gathered_task_ids = [torch.zeros_like(local_task_ids) for _ in range(self.world_size)]
        dist.all_gather(gathered_success, local_success)
        dist.all_gather(gathered_task_ids, local_task_ids)

        if self.rank != 0:
            return None

        all_success = torch.cat(gathered_success).cpu().numpy()
        all_task_ids = torch.cat(gathered_task_ids).cpu().numpy()

        result: dict[int, tuple[float, int]] = {}
        for tid in np.unique(all_task_ids):
            mask = all_task_ids == tid
            result[int(tid)] = (float(all_success[mask].mean()), int(mask.sum()))
        return result

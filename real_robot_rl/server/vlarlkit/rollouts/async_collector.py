from __future__ import annotations

import copy
import queue
import threading
import time
from pathlib import Path
from typing import Any

from vlarlkit.data.rollout_dataset import (
    RolloutDatasetWriter,
    RolloutEpisode,
)
from vlarlkit.rewards.rollout_reward import RolloutRewardResolver
from vlarlkit.rollouts.rollout import Rollout
from vlarlkit.utils.fsdp_utils import sync_fsdp_to_model
from vlarlkit.utils.logging import get_logger


logger = get_logger("vlarlkit.rollout_collector")


class AsyncRolloutCollector:
    def __init__(
        self,
        rollout: Rollout,
        *,
        reward_resolver: RolloutRewardResolver,
        queue_size: int = 4,
        archive_dir: str | Path | None = None,
        rank: int = 0,
        archive_metadata: dict[str, Any] | None = None,
        policy_update_step: int = 0,
        prefetch_rollouts: bool = True,
    ) -> None:
        self._rollout = rollout
        self._reward_resolver = reward_resolver
        self._pending_queue: queue.Queue = queue.Queue(maxsize=queue_size)
        self._ready_queue: queue.Queue = queue.Queue(maxsize=queue_size)
        self._should_stop = threading.Event()
        self._collection_done = threading.Event()
        self._postprocess_done = threading.Event()
        self._sync_requested = threading.Event()
        self._actor_lock = threading.Lock()
        self._threads: list[threading.Thread] = []
        self._started = False
        self._error: BaseException | None = None
        self._ephemeral_index = 0
        self._rank = int(rank)
        self._policy_update_step = int(policy_update_step)
        self._prefetch_rollouts = bool(prefetch_rollouts)
        self._rollout_requests = threading.Semaphore(0)
        self._collection_limit: int | None = None
        self._collected_count = 0
        self._writer = (
            RolloutDatasetWriter(
                archive_dir,
                rank=rank,
                metadata=archive_metadata,
            )
            if archive_dir is not None
            else None
        )

    @property
    def actor_model(self):
        return self._rollout.actor_model

    def start(self, max_episodes: int | None = None) -> None:
        if self._started:
            return
        if max_episodes is not None and max_episodes < 0:
            raise ValueError("max_episodes must be non-negative or None")
        self._collection_limit = max_episodes
        self._started = True
        self._rollout.init_rollout()
        if not self._prefetch_rollouts and max_episodes != 0:
            self._rollout_requests.release()
        self._threads = [
            threading.Thread(
                target=self._collect_loop,
                daemon=True,
                name="rollout-thread",
            ),
            threading.Thread(
                target=self._postprocess_loop,
                daemon=True,
                name="rollout-postprocess-thread",
            ),
        ]
        for thread in self._threads:
            thread.start()

    def sync_actor(self, source_model: Any, *, policy_update_step: int) -> None:
        """Synchronize between episodes so one episode has one behavior policy."""
        self._sync_requested.set()
        try:
            with self._actor_lock:
                sync_fsdp_to_model(source_model, self.actor_model)
                self._policy_update_step = int(policy_update_step)
        finally:
            self._sync_requested.clear()

    def request_next(self) -> None:
        if not self._prefetch_rollouts:
            self._rollout_requests.release()

    def get(self, timeout: float = 1.0) -> RolloutEpisode | None:
        while not self._postprocess_done.is_set() or not self._ready_queue.empty():
            try:
                item = self._ready_queue.get(timeout=timeout)
            except queue.Empty:
                continue
            if isinstance(item, BaseException):
                raise RuntimeError("Async rollout collector failed") from item
            return item
        if self._error is not None:
            raise RuntimeError("Async rollout collector failed") from self._error
        return None

    def close(self) -> None:
        self._should_stop.set()
        for thread in self._threads:
            thread.join(timeout=10)

    def _queue_put(self, target: queue.Queue, value: Any) -> None:
        while not self._should_stop.is_set():
            try:
                target.put(value, timeout=1.0)
                return
            except queue.Full:
                continue

    def _report_failure(self, exc: BaseException) -> None:
        self._error = exc
        logger.exception("Async rollout collector failed", exc_info=exc)
        try:
            self._ready_queue.put_nowait(exc)
        except queue.Full:
            pass
        self._should_stop.set()

    def _collect_loop(self) -> None:
        try:
            while not self._should_stop.is_set():
                if (
                    self._collection_limit is not None
                    and self._collected_count >= self._collection_limit
                ):
                    break
                if not self._prefetch_rollouts:
                    while not self._should_stop.is_set():
                        if self._rollout_requests.acquire(timeout=1.0):
                            break
                    if self._should_stop.is_set():
                        break
                while self._sync_requested.is_set() and not self._should_stop.is_set():
                    time.sleep(0.05)
                if self._should_stop.is_set():
                    break
                with self._actor_lock:
                    if self._sync_requested.is_set():
                        continue
                    policy_update_step = self._policy_update_step
                    rollout_info = self._rollout.rollout_one_epoch()
                    rollout_result = copy.deepcopy(self._rollout.rollout_result)
                    self._rollout.rollout_result.clear()
                self._collected_count += 1
                self._queue_put(
                    self._pending_queue,
                    {
                        "rollout_result": rollout_result,
                        "rollout_info": copy.deepcopy(rollout_info),
                        "policy_update_step": policy_update_step,
                    },
                )
        except BaseException as exc:
            self._report_failure(exc)
        finally:
            self._collection_done.set()

    def _postprocess_loop(self) -> None:
        try:
            while (
                not self._should_stop.is_set()
                and (not self._collection_done.is_set() or not self._pending_queue.empty())
            ):
                try:
                    pending = self._pending_queue.get(timeout=1.0)
                except queue.Empty:
                    continue
                episode = self._build_episode(
                    pending["rollout_result"],
                    pending["rollout_info"],
                    policy_update_step=pending["policy_update_step"],
                )
                if not self._reward_resolver.resolve(episode):
                    logger.error(
                        "Reward failed for archived episode %s/%s; keeping it out of replay",
                        episode.dataset_id,
                        episode.episode_id,
                    )
                    self.request_next()
                    continue
                self._queue_put(self._ready_queue, episode)
        except BaseException as exc:
            self._report_failure(exc)
        finally:
            self._postprocess_done.set()

    def _build_episode(
        self,
        rollout_result,
        rollout_info,
        *,
        policy_update_step: int,
    ) -> RolloutEpisode:
        if self._writer is not None:
            return self._writer.save_episode(
                rollout_result,
                rollout_info,
                metadata={
                    "rank": self._rank,
                    "behavior_policy": (
                        "base" if self._rollout.base_model_only else "policy"
                    ),
                    "policy_update_step": policy_update_step,
                },
            )

        episode_id = f"live-rank{self._rank:03d}-{self._ephemeral_index:06d}"
        self._ephemeral_index += 1
        return RolloutEpisode(
            rollout_result=rollout_result,
            rollout_info=rollout_info,
            dataset_id=f"live-rank{self._rank:03d}",
            episode_id=episode_id,
        )

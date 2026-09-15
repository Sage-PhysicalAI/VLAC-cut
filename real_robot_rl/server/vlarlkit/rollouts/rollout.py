from typing import Any

from vlarlkit.data.io_struct import RolloutResult
from vlarlkit.utils.conversion_utils import to_numpy
from vlarlkit.utils.action_utils import prepare_actions

import torch
import numpy as np


class Rollout:
    def __init__(self, cfg, env, actor_model, rollout_result: RolloutResult | None = None, mode="train",
                 is_onpolicy: bool = True, base_model_only: bool = False,
                 policy_mode: str | None = None):
        self.cfg = cfg
        self.env = env
        self.actor_model = actor_model
        self.actor_model.eval()
        self.rollout_result = rollout_result
        self.mode = mode
        self.base_model_only = bool(base_model_only)
        self._policy_mode = policy_mode or mode
        self._is_onpolicy = is_onpolicy
        self._bootstrap_type = str(cfg.algorithm.get("bootstrap_type", "none"))
        self._gamma = float(cfg.algorithm.get("gamma", 0.99))
        self._agg_reward = str(cfg.algorithm.get("agg_reward", "sum"))
        self._reward_type = str(cfg.algorithm.get("reward_type", "chunk_level"))
        self._actor_handoff = str(
            cfg.algorithm.get("rlt_actor_handoff", "none")
        )
        self._handoff_key = str(
            cfg.algorithm.get(
                "rlt_actor_handoff_proximity_key",
                "gripper_carrot_dist",
            )
        )
        self._handoff_threshold = float(
            cfg.algorithm.get("rlt_actor_handoff_proximity_threshold", 0.08)
        )
        if self._actor_handoff not in {"none", "after_proximity"}:
            raise ValueError(
                "algorithm.rlt_actor_handoff must be 'none' or "
                "'after_proximity'."
            )
        self._transition_stride = int(
            cfg.algorithm.get("rlt_transition_stride", 0)
        )
        if self._transition_stride < 0:
            raise ValueError("algorithm.rlt_transition_stride must be non-negative.")
        self._sparse_terminal_reward = bool(
            cfg.algorithm.get("rlt_sparse_terminal_reward", False)
        )
        self._actor_control_mask = None

        self.init_rollout()

    def _predict_action_batch(self, obs):
        if self.base_model_only:
            if not hasattr(self.actor_model, "predict_base_action_batch"):
                raise AttributeError(
                    "base_model_only=true requires actor_model to define "
                    "predict_base_action_batch()."
                )
            predictor = self.actor_model.predict_base_action_batch
        else:
            predictor = self.actor_model.predict_action_batch
        actions, info = predictor(
            obs,
            mode=self._policy_mode,
            **self._sampling_kwargs(),
        )
        if self._actor_handoff == "none":
            return actions, info
        if self._actor_control_mask is None:
            self._actor_control_mask = np.zeros(actions.shape[0], dtype=bool)
        forward_inputs = info.get("forward_inputs")
        if forward_inputs is not None:
            forward_inputs["actor_control_mask"] = self._actor_control_mask.copy()
        if self.base_model_only:
            return actions, info
        base_actions = info.get("base_actions")
        if base_actions is None:
            raise KeyError(
                "RLT proximity handoff requires predict_action_batch() to "
                "return info['base_actions']."
            )
        mask = self._actor_control_mask.reshape(-1, 1, 1)
        return np.where(mask, actions, base_actions), info

    def init_rollout(self) -> None:
        if self.rollout_result is not None:
            self.rollout_result.clear()

    def _get_bootstrap_values(self, obs):
        """Compute V(obs) using the actor model for value bootstrapping."""
        with torch.no_grad():
            _, info = self._predict_action_batch(obs)
        values = info.get("prev_values")
        if values is None:
            return None
        values = to_numpy(values)
        if values.ndim > 1 and values.shape[-1] == 1:
            values = values.squeeze(-1)
        return values.astype(np.float32)

    def _sampling_kwargs(self) -> dict[str, Any]:
        params = self.cfg.algorithm.get("sampling_params", {})
        kwargs = {key: params[key] for key in params} if params else {}
        train_temperature = kwargs.pop("temperature_train", None)
        eval_temperature = kwargs.pop("temperature_eval", None)
        temperature = train_temperature if self._policy_mode == "train" else eval_temperature
        if temperature is not None:
            kwargs["temperature"] = float(temperature)
        return kwargs

    def _process_chunk_feedback(self, rewards, terminations, truncations):
        if self._reward_type == "action_level":
            cum_done = np.cumsum(np.logical_or(terminations, truncations), axis=-1)
            shifted = np.zeros_like(cum_done)
            shifted[..., 1:] = cum_done[..., :-1]
            valid_mask = shifted == 0
            return (
                rewards * valid_mask.astype(rewards.dtype),
                terminations,
                truncations,
            )

        elif self._reward_type == "chunk_level":
            if self._agg_reward == "sum":
                dones = np.logical_or(terminations, truncations)
                cum_done = np.cumsum(dones, axis=-1)
                shifted = np.zeros_like(cum_done)
                shifted[..., 1:] = cum_done[..., :-1]
                valid_mask = (shifted == 0).astype(rewards.dtype)
                rewards = (rewards * valid_mask).sum(-1)
            elif self._agg_reward == "max":
                rewards = rewards.max(-1)
            elif self._agg_reward == "discounted_sum":
                discounts = np.power(
                    self._gamma,
                    np.arange(rewards.shape[-1], dtype=np.float32),
                )
                dones = np.logical_or(terminations, truncations)
                cum_done = np.cumsum(dones, axis=-1)
                shifted = np.zeros_like(cum_done)
                shifted[..., 1:] = cum_done[..., :-1]
                valid_mask = (shifted == 0).astype(rewards.dtype)
                rewards = (rewards * valid_mask * discounts).sum(-1)
            else:
                raise ValueError(
                    f"Unknown agg_reward: {self._agg_reward!r}, expected "
                    "'sum', 'max', or 'discounted_sum'"
                )

            terminations = terminations.any(-1)
            truncations = truncations.any(-1)
            return rewards, terminations, truncations
        else:
            raise ValueError(
                f"Unknown reward_type: {self._reward_type!r}. "
                "Expected 'chunk_level' or 'action_level'."
            )

    def _bootstrap_terminations(self) -> None:
        terms = np.stack(self.rollout_result.terminations)
        vals = np.stack(self.rollout_result.prev_values)
        if vals.ndim > terms.ndim and vals.shape[-1] == 1:
            vals = vals.squeeze(-1)

        if self._reward_type == "action_level":
            terms = terms.astype(bool)
            vals = vals.astype(np.float32)
            num_steps, _, chunk_size = terms.shape

            for t in range(num_steps):
                for c in range(chunk_size):
                    if t == num_steps - 1 and c == chunk_size - 1:
                        continue
                    mask = terms[t, :, c]
                    if not mask.any():
                        continue
                    if c + 1 < chunk_size:
                        next_values = vals[t, :, c + 1]
                    else:
                        next_values = vals[t + 1, :, 0]
                    self.rollout_result.rewards[t] = self.rollout_result.rewards[t].copy()
                    self.rollout_result.rewards[t][mask, c] += self._gamma * next_values[mask]

        elif self._reward_type == "chunk_level":
            for t in range(len(self.rollout_result.rewards) - 1):
                mask = terms[t].astype(bool)
                if not mask.any():
                    continue
                self.rollout_result.rewards[t] = self.rollout_result.rewards[t].copy()
                self.rollout_result.rewards[t][mask] += self._gamma * vals[t + 1][mask]

        else:
            raise ValueError(
                f"Unknown reward_type: {self._reward_type!r}. "
                "Expected 'chunk_level' or 'action_level'."
            )

    def _bootstrap_truncations(self, obs) -> None:
        last_values = self._get_bootstrap_values(obs)
        if last_values is None:
            return

        last_terminations = np.asarray(
            self.rollout_result.terminations[-1], dtype=bool
        )
        if self._reward_type == "action_level":
            bootstrap_mask = ~last_terminations.any(axis=-1)
            if bootstrap_mask.any():
                last_rewards = self.rollout_result.rewards[-1].copy()
                bootstrap_values = (
                    last_values[:, 0]
                    if last_values.ndim == 2
                    else last_values
                )
                last_rewards[bootstrap_mask, -1] += (
                    self._gamma * bootstrap_values[bootstrap_mask]
                )
                self.rollout_result.rewards[-1] = last_rewards
        elif self._reward_type == "chunk_level":
            bootstrap_mask = ~last_terminations
            if bootstrap_mask.any():
                last_rewards = self.rollout_result.rewards[-1].copy()
                last_rewards[bootstrap_mask] += (
                    self._gamma * last_values[bootstrap_mask]
                )
                self.rollout_result.rewards[-1] = last_rewards
        else:
            raise ValueError(
                f"Unknown reward_type: {self._reward_type!r}. "
                "Expected 'chunk_level' or 'action_level'."
            )

    def _update_actor_handoff(self, env_info) -> None:
        if self._actor_handoff != "after_proximity":
            return
        if self._handoff_key not in env_info:
            raise KeyError(
                "RLT proximity handoff could not find "
                f"env_info[{self._handoff_key!r}]."
            )
        proximity = np.asarray(env_info[self._handoff_key]).reshape(-1)
        self._actor_control_mask |= proximity <= self._handoff_threshold

    def _initialize_handoff_from_reset(self, obs, env_info) -> None:
        if self._actor_handoff != "after_proximity":
            return
        num_envs = len(obs["states"])
        self._actor_control_mask = np.zeros(num_envs, dtype=bool)
        if self._handoff_key in env_info:
            self._update_actor_handoff(env_info)

    def _prepare_chunk_actions(self, actions):
        return prepare_actions(
            raw_chunk_actions=actions,
            env_type=self.cfg.env[self.mode].env_type,
            model_backend=self.cfg.model.backend,
            num_action_chunks=self.cfg.model.num_action_chunks,
            action_dim=self.cfg.model.action_dim,
            action_scale=float(self.cfg.model.get("maniskill_action_scale", 1.0)),
            policy=self.cfg.model.get("policy_setup", None),
            maniskill_action_mode=str(
                self.cfg.model.get("maniskill_action_mode", "legacy")
            ),
        )

    def _rollout_one_epoch_strided(self):
        if self.rollout_result is None:
            raise ValueError("Strided RLT collection requires a rollout result.")
        if self._reward_type != "chunk_level":
            raise ValueError("Strided RLT collection requires chunk-level rewards.")

        max_episode_steps = int(self.cfg.env[self.mode].max_episode_steps)
        chunk_size = int(self.cfg.model.num_action_chunks)
        stride = self._transition_stride
        if stride > chunk_size or chunk_size % stride != 0:
            raise ValueError(
                "algorithm.rlt_transition_stride must divide "
                f"model.num_action_chunks ({chunk_size}), got {stride}."
            )

        obs, reset_info = self.env.reset()
        self._actor_control_mask = None
        self._initialize_handoff_from_reset(obs, reset_info)
        primitive_obs = [obs.copy()]
        primitive_actions = []
        primitive_rewards = []
        primitive_terminations = []
        primitive_truncations = []
        primitive_infos = []
        forward_inputs = {}
        actor_control_steps = None
        env_info = None
        pending_success = None
        success_labeled = None
        logical_done = None

        while len(primitive_actions) < max_episode_steps:
            chunk_start = len(primitive_actions)
            with torch.no_grad():
                actions, info = self._predict_action_batch(obs)
            forward_inputs[chunk_start] = to_numpy(info["forward_inputs"])
            actions = self._prepare_chunk_actions(actions)

            for chunk_index in range(chunk_size):
                if len(primitive_actions) >= max_episode_steps:
                    break
                next_obs, rewards, terminations, truncations, env_info = self.env.step(
                    actions[:, chunk_index]
                )
                rewards = np.asarray(rewards).copy()
                terminations = np.asarray(terminations).copy()
                truncations = np.asarray(truncations).copy()
                if pending_success is None:
                    pending_success = np.zeros(rewards.shape[0], dtype=bool)
                    success_labeled = np.zeros(rewards.shape[0], dtype=bool)
                    logical_done = np.zeros(rewards.shape[0], dtype=bool)
                if self._sparse_terminal_reward:
                    success_signal = env_info.get("success")
                    if success_signal is None:
                        success_signal = rewards > 0
                    success_signal = np.asarray(success_signal, dtype=bool)
                    pending_success |= success_signal.reshape(
                        success_signal.shape[0], -1
                    ).any(axis=-1)
                    rewards = np.zeros_like(rewards)
                    terminations = np.zeros_like(terminations, dtype=bool)
                primitive_actions.append(actions[:, chunk_index].copy())
                primitive_rewards.append(rewards)
                primitive_terminations.append(terminations)
                primitive_truncations.append(truncations)
                primitive_infos.append(env_info)
                primitive_obs.append(next_obs.copy())
                obs = next_obs.copy()

                primitive_step = len(primitive_actions)
                if primitive_step % stride == 0 and primitive_step % chunk_size != 0:
                    with torch.no_grad():
                        _, stride_info = self._predict_action_batch(obs)
                    forward_inputs[primitive_step] = to_numpy(
                        stride_info["forward_inputs"]
                    )

                raw_done = np.asarray(terminations, dtype=bool) | np.asarray(
                    truncations, dtype=bool
                )
                logical_done |= raw_done.reshape(raw_done.shape[0], -1).any(axis=-1)
                if bool(logical_done.all()):
                    break

            if self._sparse_terminal_reward:
                newly_successful = pending_success & ~success_labeled
                if newly_successful.any():
                    primitive_rewards[-1][newly_successful] = 1.0
                    primitive_terminations[-1][newly_successful] = True
                    success_labeled |= newly_successful
                    logical_done |= newly_successful

            self._update_actor_handoff(env_info)
            if self._actor_control_mask is not None:
                if actor_control_steps is None:
                    actor_control_steps = np.zeros_like(
                        self._actor_control_mask, dtype=np.float32
                    )
                actor_control_steps += self._actor_control_mask.astype(np.float32)

            if logical_done.all():
                break

        final_step = len(primitive_actions)
        if final_step % stride == 0 and final_step not in forward_inputs:
            with torch.no_grad():
                _, final_info = self._predict_action_batch(obs)
            forward_inputs[final_step] = to_numpy(final_info["forward_inputs"])

        for start in range(0, final_step - chunk_size + 1, stride):
            end = start + chunk_size
            if start not in forward_inputs or end not in forward_inputs:
                continue
            rewards = np.stack(primitive_rewards[start:end], axis=1)
            terminations = np.stack(primitive_terminations[start:end], axis=1)
            truncations = np.stack(primitive_truncations[start:end], axis=1)
            rewards, terminations, truncations = self._process_chunk_feedback(
                rewards,
                terminations,
                truncations,
            )
            self.rollout_result.append_step(
                obs=primitive_obs[start],
                next_obs=primitive_obs[end],
                actions=np.stack(primitive_actions[start:end], axis=1),
                rewards=rewards,
                terminations=terminations,
                truncations=truncations,
                forward_inputs=forward_inputs[start],
                env_info=primitive_infos[end - 1],
            )
            self.rollout_result.next_forward_inputs.append(forward_inputs[end])

        if not self.cfg.env[self.mode].use_fixed_reset_state_ids:
            self.env.update_reset_state_ids()

        episode_info = env_info["episode"]
        if actor_control_steps is not None:
            num_chunks = max(1, (final_step + chunk_size - 1) // chunk_size)
            episode_info["actor_control_fraction"] = actor_control_steps / num_chunks
        return episode_info

    def rollout_one_epoch(self):
        if self._transition_stride > 0 and not self._is_onpolicy:
            return self._rollout_one_epoch_strided()

        max_episode_steps = int(self.cfg.env[self.mode].max_episode_steps)
        num_action_chunks = int(self.cfg.model.num_action_chunks)
        num_chunk_steps = (
            max_episode_steps + num_action_chunks - 1
        ) // num_action_chunks

        obs, reset_info = self.env.reset()
        self._actor_control_mask = None
        self._initialize_handoff_from_reset(obs, reset_info)
        actor_control_steps = None
        total_chunk_steps = 0

        for _ in range(num_chunk_steps):
            with torch.no_grad():
                actions, info = self._predict_action_batch(obs)
            actions = self._prepare_chunk_actions(actions)
            next_obs, rewards, terminations, truncations, env_info = self.env.chunk_step(actions)
            rewards, terminations, truncations = self._process_chunk_feedback(
                rewards,
                terminations,
                truncations,
            )

            if self.rollout_result is not None:
                self.rollout_result.append_step(
                    obs=obs,
                    next_obs=next_obs,
                    actions=actions,
                    rewards=rewards,
                    terminations=terminations,
                    truncations=truncations,
                    prev_logprobs=info.get("prev_logprobs"),
                    prev_values=info.get("prev_values"),
                    forward_inputs=info.get("forward_inputs"),
                    env_info=env_info,
                )
            obs = next_obs.copy()
            if self._actor_handoff == "after_proximity":
                self._update_actor_handoff(env_info)
                if actor_control_steps is None:
                    actor_control_steps = np.zeros_like(
                        self._actor_control_mask, dtype=np.float32
                    )
                actor_control_steps += self._actor_control_mask.astype(np.float32)
                total_chunk_steps += 1
            done = np.asarray(terminations, dtype=bool) | np.asarray(
                truncations,
                dtype=bool,
            )
            if done.ndim > 1:
                done = done.any(axis=-1)
            if bool(done.all()):
                break

        # On-policy: bootstrap the value function into the rewards.
        # Two modes:
        #   standard — only at epoch end (truncation)
        #   always   — epoch end + every intermediate termination step
        if self._bootstrap_type != "none" and self._is_onpolicy and self.rollout_result is not None:
            if self._bootstrap_type == "always":
                self._bootstrap_terminations()

            # Epoch-end: all envs are truncated, bootstrap V(last_obs)
            self._bootstrap_truncations(obs)

        # Off-policy: run one extra predict to get forward_inputs for the
        # last next_obs, then temporal-shift to build next_forward_inputs.
        if not self._is_onpolicy and self.rollout_result is not None:
            with torch.no_grad():
                _, extra_info = self._predict_action_batch(obs)
            extra_fi = extra_info.get("forward_inputs")
            if extra_fi is not None:
                self.rollout_result.forward_inputs.append(to_numpy(extra_fi))
                self.rollout_result.build_next_forward_inputs()

        # Update reset state ids for next epoch rollouts
        if not self.cfg.env[self.mode].use_fixed_reset_state_ids:
            self.env.update_reset_state_ids()

        episode_info = env_info["episode"]
        if actor_control_steps is not None:
            episode_info["actor_control_fraction"] = (
                actor_control_steps / max(total_chunk_steps, 1)
            )
        return episode_info

    def run_rollout(self, rollout_epochs: int):
        rollout_infos = []
        for epoch in range(rollout_epochs):
            rollout_infos.append(self.rollout_one_epoch())
        rollout_infos = {k: np.concatenate([info[k] for info in rollout_infos]) for k in rollout_infos[0]}
        return rollout_infos

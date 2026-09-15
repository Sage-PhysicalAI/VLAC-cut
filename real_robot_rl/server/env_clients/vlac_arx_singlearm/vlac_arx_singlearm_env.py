from __future__ import annotations

import logging
from typing import Any, Optional, Union

import numpy as np
import torch
from PIL import Image

try:
    import gym
except ModuleNotFoundError:
    import gymnasium as gym

from env_clients.vlac_arx_singlearm.zmq_client import VlacArxSingleArmZmqClient


logger = logging.getLogger(__name__)


class VlacArxSingleArmEnv(gym.Env):
    _ROBOT_RUNTIME_CONFIG_KEYS = frozenset({
        "smoothing_alpha",
        "control_freq",
        "interpolation_steps",
        "chunk_action_mode",
        "video_reward_recording",
        "video_reward_sample_hz",
        "video_reward_output_dir",
        "video_reward_camera",
        "raw_video_recording",
        "raw_video_fps",
        "raw_video_output_dir",
        "raw_video_camera",
        "reset_user_confirmation_required",
        "reset_user_confirmation_timeout_sec",
        "reset_user_confirmation_prompt",
        "operator_episode_control",
    })

    def __init__(self, cfg, num_envs, total_num_processes, rank: int = 0):
        self._cfg = cfg
        self._rank = int(rank)
        self.num_envs = int(num_envs)
        self._total_num_processes = int(total_num_processes)
        assert self.num_envs > 0

        self._seed = int(cfg.get("seed", 0)) + self._rank * self.num_envs
        self._max_episode_steps = int(cfg.max_episode_steps)
        self._action_dim = cfg.get("action_dim", None)
        self._action_clip = cfg.get("action_clip", None)
        self._image_center_crop_square = bool(
            cfg.get("image_center_crop_square", False)
        )
        self._image_resize_size = self._resolve_image_resize_size(
            cfg.get("image_resize_size", None)
        )
        self._observe_after_reset = bool(cfg.get("observe_after_reset", True))

        server_specs = self._select_robot_servers()
        self._reset_options = [
            self._merged_reset_options(spec) for spec in server_specs
        ]
        self._robot_runtime_configs = [
            self._merged_robot_runtime_config(spec) for spec in server_specs
        ]
        self._configured_reset_request_timeouts = [
            self._configured_reset_request_timeout_ms(spec)
            for spec in server_specs
        ]
        self._clients = [
            VlacArxSingleArmZmqClient(
                host=spec["host"],
                port=int(spec["port"]),
                request_timeout_ms=int(
                    spec.get(
                        "request_timeout_ms",
                        cfg.get("request_timeout_ms", 10_000),
                    )
                ),
                reset_request_timeout_ms=self._effective_reset_request_timeout_ms(
                    configured_timeout_ms,
                    runtime_config,
                ),
                max_retries=int(spec.get("max_retries", cfg.get("max_retries", 1))),
                retry_sleep_sec=float(
                    spec.get("retry_sleep_sec", cfg.get("retry_sleep_sec", 0.5))
                ),
                name=spec.get("name", f"env_{env_id}"),
                connection_mode=spec.get(
                    "connection_mode",
                    cfg.get("connection_mode", "connect"),
                ),
            )
            for env_id, (spec, runtime_config, configured_timeout_ms) in enumerate(
                zip(
                    server_specs,
                    self._robot_runtime_configs,
                    self._configured_reset_request_timeouts,
                    strict=True,
                )
            )
        ]

        if bool(cfg.get("check_health_on_init", True)):
            for client in self._clients:
                client.health()

        self._configure_robot_runtime()

        self._elapsed_steps = np.zeros(self.num_envs, dtype=np.int32)
        self._returns = np.zeros(self.num_envs, dtype=np.float32)
        self._episode_truncated = np.zeros(self.num_envs, dtype=bool)
        self._human_labels = np.full(self.num_envs, -1, dtype=np.int8)
        self._episode_indices = np.zeros(self.num_envs, dtype=np.int64)
        self._current_raw_obs: list[dict[str, Any] | None] = [None] * self.num_envs

    @property
    def elapsed_steps(self):
        return self._elapsed_steps

    @property
    def info_logging_keys(self):
        return []

    def _to_plain(self, value):
        try:
            from omegaconf import OmegaConf

            if OmegaConf.is_config(value):
                return OmegaConf.to_container(value, resolve=True)
        except ModuleNotFoundError:
            pass
        return value

    def _to_plain_dict(self, value) -> dict[str, Any]:
        value = self._to_plain(value)
        return dict(value) if value is not None else {}

    def _resolve_image_resize_size(self, value) -> tuple[int, int] | None:
        value = self._to_plain(value)
        if value is None:
            return None
        if isinstance(value, (int, np.integer)):
            size = int(value)
            if size <= 0:
                raise ValueError("image_resize_size must be positive.")
            return (size, size)
        try:
            height, width = value
        except (TypeError, ValueError) as exc:
            raise ValueError(
                "image_resize_size must be null, an int, or [height, width]."
            ) from exc
        height = int(height)
        width = int(width)
        if height <= 0 or width <= 0:
            raise ValueError("image_resize_size values must be positive.")
        return (height, width)

    def _select_robot_servers(self) -> list[dict[str, Any]]:
        robot_servers = self._to_plain(self._cfg.get("robot_servers", None))
        if robot_servers is None:
            if self.num_envs != 1:
                raise ValueError(
                    "vlac_arx_singlearm with num_envs > 1 requires "
                    "cfg.robot_servers. The legacy robot_server_host/port fields "
                    "only describe one robot."
                )
            robot_servers = [
                {
                    "name": "env_0",
                    "host": self._cfg.robot_server_host,
                    "port": int(self._cfg.robot_server_port),
                }
            ]

        robot_servers = [dict(server) for server in robot_servers]
        expected_global = self.num_envs * self._total_num_processes
        if len(robot_servers) == expected_global:
            start = self._rank * self.num_envs
            robot_servers = robot_servers[start : start + self.num_envs]
        elif len(robot_servers) != self.num_envs:
            raise ValueError(
                "cfg.robot_servers must contain either this rank's local "
                f"num_envs ({self.num_envs}) endpoints or global total_num_envs "
                f"({expected_global}) endpoints, got {len(robot_servers)}."
            )

        for idx, server in enumerate(robot_servers):
            if "host" not in server or "port" not in server:
                raise ValueError(
                    f"robot_servers[{idx}] must contain 'host' and 'port'."
                )
        return robot_servers

    def _merged_reset_options(self, server_spec: dict[str, Any]) -> dict[str, Any]:
        reset_options = self._to_plain_dict(self._cfg.get("reset_options", {}))
        reset_options.update(self._to_plain_dict(server_spec.get("reset_options", {})))
        if "name" in server_spec:
            reset_options.setdefault("robot_name", server_spec["name"])
        return reset_options

    def _merged_robot_runtime_config(
        self, server_spec: dict[str, Any]
    ) -> dict[str, Any]:
        runtime_config = self._to_plain_dict(
            self._cfg.get("robot_runtime_config", {})
        )
        runtime_config.update(
            self._to_plain_dict(server_spec.get("robot_runtime_config", {}))
        )
        runtime_config = {
            key: value for key, value in runtime_config.items() if value is not None
        }
        unknown_keys = sorted(set(runtime_config) - self._ROBOT_RUNTIME_CONFIG_KEYS)
        if unknown_keys:
            raise ValueError(
                "robot_runtime_config contains unsupported keys: "
                f"{unknown_keys}. Supported keys: "
                f"{sorted(self._ROBOT_RUNTIME_CONFIG_KEYS)}."
            )
        if "reset_user_confirmation_timeout_sec" in runtime_config:
            timeout_sec = float(
                runtime_config["reset_user_confirmation_timeout_sec"]
            )
            if not np.isfinite(timeout_sec) or timeout_sec < 0.0:
                raise ValueError(
                    "reset_user_confirmation_timeout_sec must be finite and >= 0, "
                    f"got {timeout_sec}."
                )
            runtime_config["reset_user_confirmation_timeout_sec"] = timeout_sec
        return runtime_config

    def _configured_reset_request_timeout_ms(
        self,
        server_spec: dict[str, Any],
    ) -> int:
        return int(
            server_spec.get(
                "reset_request_timeout_ms",
                self._cfg.get(
                    "reset_request_timeout_ms",
                    server_spec.get(
                        "request_timeout_ms",
                        self._cfg.get("request_timeout_ms", 10_000),
                    ),
                ),
            )
        )

    def _effective_reset_request_timeout_ms(
        self,
        configured_timeout_ms: int,
        runtime_config: dict[str, Any],
    ) -> int:
        confirmation_timeout_sec = float(
            runtime_config.get("reset_user_confirmation_timeout_sec", 1200.0)
        )
        confirmation_required = bool(
            runtime_config.get("reset_user_confirmation_required", False)
        )
        # Zero means the robot waits indefinitely for Enter, so the RPC must too.
        return (
            -1
            if confirmation_required and confirmation_timeout_sec == 0.0
            else configured_timeout_ms
        )

    def _configure_robot_runtime(self) -> None:
        for client, runtime_config in zip(self._clients, self._robot_runtime_configs):
            if runtime_config:
                client.configure(**runtime_config)

    def _normalize_env_idx(self, env_idx) -> np.ndarray:
        if env_idx is None:
            return np.arange(self.num_envs, dtype=np.int64)
        if isinstance(env_idx, (int, np.integer)):
            env_idx = np.asarray([env_idx], dtype=np.int64)
        else:
            env_idx = np.asarray(env_idx, dtype=np.int64).reshape(-1)
        if (env_idx < 0).any() or (env_idx >= self.num_envs).any():
            raise IndexError(f"env_idx out of range for num_envs={self.num_envs}.")
        return env_idx

    def _reset_metrics(self, env_idx) -> None:
        self._elapsed_steps[env_idx] = 0
        self._returns[env_idx] = 0.0
        self._episode_truncated[env_idx] = False
        self._human_labels[env_idx] = -1

    def _record_step(self, env_id: int, reward: float) -> None:
        self._returns[env_id] += float(reward)

    def _episode_info(self) -> dict[str, np.ndarray]:
        info = {
            "return": self._returns.copy(),
            "episode_len": self._elapsed_steps.copy(),
            "reward": self._returns / np.maximum(self._elapsed_steps, 1),
            "human_label": self._human_labels.copy(),
            "human_success": self._human_labels == 1,
        }
        if np.isin(self._human_labels, (0, 1)).all():
            info["success_once"] = self._human_labels == 1
        return info

    def _parse_image(self, image) -> np.ndarray:
        image = np.asarray(image)
        if image.ndim == 3 and image.shape[0] in (1, 3, 4) and image.shape[-1] not in (
            1,
            3,
            4,
        ):
            image = np.moveaxis(image, 0, -1)
        if image.ndim != 3:
            raise ValueError(f"Expected image with 3 dims, got shape {image.shape}.")
        if image.shape[-1] == 4:
            image = image[..., :3]
        if image.shape[-1] != 3:
            raise ValueError(f"Expected RGB image, got shape {image.shape}.")
        if np.issubdtype(image.dtype, np.floating):
            if image.size > 0 and image.max() <= 1.0:
                image = image * 255.0
            image = np.clip(image, 0, 255).astype(np.uint8)
        elif image.dtype != np.uint8:
            image = np.clip(image, 0, 255).astype(np.uint8)
        return np.ascontiguousarray(image)

    def _preprocess_image(self, image: np.ndarray) -> np.ndarray:
        if self._image_center_crop_square:
            height, width = image.shape[:2]
            side = min(height, width)
            top = (height - side) // 2
            left = (width - side) // 2
            image = image[top : top + side, left : left + side]

        if self._image_resize_size is not None:
            target_height, target_width = self._image_resize_size
            if image.shape[:2] != (target_height, target_width):
                pil_image = Image.fromarray(np.ascontiguousarray(image))
                image = np.asarray(
                    pil_image.resize(
                        (target_width, target_height),
                        resample=Image.Resampling.BILINEAR,
                    ),
                    dtype=np.uint8,
                )

        return np.ascontiguousarray(image)

    def _process_image(self, image) -> np.ndarray:
        return self._preprocess_image(self._parse_image(image))

    def _extract_observation(self, result: dict[str, Any]) -> dict[str, Any]:
        if "observation" not in result:
            raise ValueError("VLAC ARX single-arm response is missing 'observation'.")
        observation = result["observation"]
        if not isinstance(observation, dict):
            raise ValueError("VLAC ARX single-arm 'observation' must be a dict.")
        return observation

    def _extract_camera_images(self, raw_obs: dict[str, Any]) -> dict[str, np.ndarray]:
        camera_images = {}
        rgb = raw_obs.get("rgb", None)
        if isinstance(rgb, dict):
            for camera_name, image in rgb.items():
                if image is not None:
                    camera_images[str(camera_name)] = self._process_image(image)
        return camera_images

    def _extract_wrist_image(
        self,
        raw_obs: dict[str, Any],
        camera_images: dict[str, np.ndarray],
    ) -> np.ndarray:
        if raw_obs.get("wrist_image", None) is not None:
            return self._process_image(raw_obs["wrist_image"])

        if "wrist" in camera_images:
            return camera_images["wrist"]
        raise ValueError(
            "VLAC ARX single-arm observation is missing 'wrist_image'."
        )

    def _split_raw_obs(self, raw_obs: dict[str, Any]):
        if "instruction" not in raw_obs:
            raise ValueError(
                "VLAC ARX single-arm observation is missing 'instruction'. "
                "Task instruction must come from the robot service."
            )
        if "state" not in raw_obs:
            raise ValueError("VLAC ARX single-arm observation is missing 'state'.")

        camera_images = self._extract_camera_images(raw_obs)
        if "main_image" in raw_obs:
            main_image = self._process_image(raw_obs["main_image"])
        elif "full_image" in raw_obs:
            main_image = self._process_image(raw_obs["full_image"])
        elif "front_image" in raw_obs:
            main_image = self._process_image(raw_obs["front_image"])
        elif "front" in camera_images:
            main_image = camera_images["front"]
        else:
            raise ValueError(
                "VLAC ARX single-arm observation is missing 'main_image' or "
                "a named 'front' camera."
            )

        wrist_image = self._extract_wrist_image(raw_obs, camera_images)
        camera_images.setdefault("front", main_image)
        camera_images.setdefault("wrist", wrist_image)
        state = np.asarray(raw_obs["state"], dtype=np.float32).reshape(-1)
        return (
            main_image,
            wrist_image,
            state,
            str(raw_obs["instruction"]),
            camera_images,
        )

    def _wrap_current_obs(self) -> dict[str, Any]:
        missing = [idx for idx, obs in enumerate(self._current_raw_obs) if obs is None]
        if missing:
            raise RuntimeError(
                f"Missing observations for env ids {missing}. Call reset() first."
            )

        main_images = []
        wrist_image_batch = []
        states = []
        task_descriptions = []
        camera_image_dicts = []
        for raw_obs in self._current_raw_obs:
            main_image, wrist_image, state, instruction, camera_images = (
                self._split_raw_obs(raw_obs)
            )
            main_images.append(main_image)
            wrist_image_batch.append(wrist_image)
            states.append(state)
            task_descriptions.append(instruction)
            camera_image_dicts.append(camera_images)

        wrapped = {
            "main_images": np.stack(main_images),
            "wrist_image": np.stack(wrist_image_batch),
            "extra_view_images": None,
            "states": np.stack(states).astype(np.float32, copy=False),
            "task_descriptions": task_descriptions,
        }

        camera_names = sorted(
            {name for camera_images in camera_image_dicts for name in camera_images}
        )
        if camera_names:
            wrapped["camera_images"] = {}
            for camera_name in camera_names:
                target_shape = None
                for camera_images in camera_image_dicts:
                    if camera_name in camera_images:
                        target_shape = camera_images[camera_name].shape
                        break
                assert target_shape is not None
                stacked_images = []
                for camera_images in camera_image_dicts:
                    if camera_name in camera_images:
                        stacked_images.append(camera_images[camera_name])
                    else:
                        stacked_images.append(np.zeros(target_shape, dtype=np.uint8))
                wrapped["camera_images"][camera_name] = np.stack(stacked_images)
        return wrapped

    def _prepare_action(self, action) -> np.ndarray:
        if isinstance(action, torch.Tensor):
            action = action.detach().cpu().numpy()
        action = np.asarray(action, dtype=np.float32).reshape(-1)
        if self._action_dim is not None and action.shape[0] != int(self._action_dim):
            raise ValueError(
                f"Expected action_dim={int(self._action_dim)}, got {action.shape[0]}."
            )
        if not np.isfinite(action).all():
            raise ValueError("VLAC ARX single-arm action contains non-finite values.")
        if self._action_clip is not None:
            clip = float(self._action_clip)
            action = np.clip(action, -clip, clip)
        return action

    def _prepare_action_chunk(self, action_chunk) -> np.ndarray:
        action_chunk = np.asarray(action_chunk, dtype=np.float32)
        if action_chunk.ndim != 2:
            raise ValueError(
                "VLAC ARX single-arm action chunk must have shape "
                f"[chunk_size, action_dim], got {action_chunk.shape}."
            )
        return np.stack([self._prepare_action(action) for action in action_chunk])

    def _seed_for_env(self, env_id: int) -> int:
        return int(self._seed + self._episode_indices[env_id] * self.num_envs + env_id)

    def update_reset_state_ids(
        self, env_idx: Optional[Union[int, list[int], np.ndarray]] = None
    ):
        env_idx = self._normalize_env_idx(env_idx)
        self._episode_indices[env_idx] += 1
        return self._episode_indices[env_idx].copy()

    def _resolve_reset_seeds(self, env_idx: np.ndarray, reset_state_ids) -> np.ndarray:
        if reset_state_ids is None:
            return np.asarray([self._seed_for_env(int(env_id)) for env_id in env_idx])

        reset_state_ids = np.asarray(reset_state_ids, dtype=np.int64).reshape(-1)
        if len(reset_state_ids) == self.num_envs:
            return reset_state_ids[env_idx]
        if len(reset_state_ids) == len(env_idx):
            return reset_state_ids
        raise ValueError(
            f"reset_state_ids must have length {self.num_envs} or {len(env_idx)}, "
            f"got {len(reset_state_ids)}."
        )

    def reset(
        self,
        env_idx: Optional[Union[int, list[int], np.ndarray]] = None,
        reset_state_ids=None,
    ):
        env_idx = self._normalize_env_idx(env_idx)
        seeds = self._resolve_reset_seeds(env_idx, reset_state_ids)
        reset_infos = [None] * self.num_envs

        for local_pos, env_id in enumerate(env_idx):
            env_id = int(env_id)
            result = self._clients[env_id].reset(
                seed=int(seeds[local_pos]),
                options=self._reset_options[env_id],
            )
            reset_infos[env_id] = dict(result.get("info", {}))
            if self._observe_after_reset:
                observe_result = self._clients[env_id].observe()
                self._current_raw_obs[env_id] = self._extract_observation(
                    observe_result
                )
                reset_infos[env_id]["post_reset_observe_info"] = dict(
                    observe_result.get("info", {})
                )
            else:
                self._current_raw_obs[env_id] = self._extract_observation(result)

        self._reset_metrics(env_idx)
        return self._wrap_current_obs(), {"robot_infos": reset_infos}

    def reset_to_states(self, *args, **kwargs):
        raise NotImplementedError(
            "vlac_arx_singlearm does not support reset_to_states."
        )

    def observe(self, env_idx: Optional[Union[int, list[int], np.ndarray]] = None):
        env_idx = self._normalize_env_idx(env_idx)
        observe_infos = [None] * self.num_envs
        for env_id in env_idx:
            env_id = int(env_id)
            result = self._clients[env_id].observe()
            self._current_raw_obs[env_id] = self._extract_observation(result)
            observe_infos[env_id] = dict(result.get("info", {}))
        return self._wrap_current_obs(), {"robot_infos": observe_infos}

    def configure(self, **kwargs):
        if "reset_user_confirmation_timeout_sec" in kwargs:
            timeout_sec = float(kwargs["reset_user_confirmation_timeout_sec"])
            if not np.isfinite(timeout_sec) or timeout_sec < 0.0:
                raise ValueError(
                    "reset_user_confirmation_timeout_sec must be finite and >= 0, "
                    f"got {timeout_sec}."
                )
            kwargs["reset_user_confirmation_timeout_sec"] = timeout_sec

        results = [client.configure(**kwargs) for client in self._clients]
        reset_keys = {
            "reset_user_confirmation_required",
            "reset_user_confirmation_timeout_sec",
            "reset_user_confirmation_prompt",
        }
        reset_updates = {key: kwargs[key] for key in reset_keys if key in kwargs}
        if reset_updates:
            for client, configured_timeout_ms, runtime_config in zip(
                self._clients,
                self._configured_reset_request_timeouts,
                self._robot_runtime_configs,
                strict=True,
            ):
                runtime_config.update(reset_updates)
                client.set_reset_request_timeout_ms(
                    self._effective_reset_request_timeout_ms(
                        configured_timeout_ms,
                        runtime_config,
                    )
                )
        return results

    def finalize_episode(
        self,
        reason: str = "training_complete",
        env_idx: Optional[Union[int, list[int], np.ndarray]] = None,
    ):
        env_idx = self._normalize_env_idx(env_idx)
        results = [None] * self.num_envs
        failures = []
        for env_id in env_idx:
            env_id = int(env_id)
            try:
                results[env_id] = self._finalize_client_episode(
                    env_id,
                    reason=reason,
                )
            except Exception as exc:  # noqa: BLE001 - still notify other robots.
                failures.append((env_id, exc))
                logger.warning(
                    "Failed to finalize robot episode %d after %s: %s",
                    env_id,
                    reason,
                    exc,
                )
        if failures:
            details = "; ".join(
                f"robot {env_id}: {exc}" for env_id, exc in failures
            )
            raise RuntimeError(f"Failed to finalize one or more robot episodes: {details}")
        return results

    def _finalize_client_episode(self, env_id: int, *, reason: str):
        result = self._clients[env_id].finalize_episode(reason=reason)
        if isinstance(result, dict):
            raw_video = result.get("raw_video")
            if isinstance(raw_video, dict) and (
                raw_video.get("complete") is False or raw_video.get("error")
            ):
                logger.warning(
                    "Robot episode %d stopped recording but raw video did not "
                    "finalize cleanly after %s: %s",
                    env_id,
                    reason,
                    raw_video.get("error") or "complete=false",
                )
        return result

    def step(self, actions=None):
        if actions is None:
            raise ValueError("VLAC ARX single-arm step requires an action.")
        if isinstance(actions, dict):
            actions = actions["actions"]
        if isinstance(actions, torch.Tensor):
            actions = actions.detach().cpu().numpy()
        actions = np.asarray(actions, dtype=np.float32)
        if actions.ndim == 1:
            actions = actions.reshape(1, 1, -1)
        elif actions.ndim == 2:
            actions = actions[:, None, :]

        obs, rewards, terminations, truncations, infos = self.chunk_step(actions)
        return (
            obs,
            rewards[:, -1],
            terminations[:, -1],
            truncations[:, -1],
            infos,
        )

    def chunk_step(self, chunk_actions):
        if isinstance(chunk_actions, torch.Tensor):
            chunk_actions = chunk_actions.detach().cpu().numpy()
        chunk_actions = np.asarray(chunk_actions, dtype=np.float32)
        if chunk_actions.ndim == 2:
            chunk_actions = chunk_actions[:, None, :]
        if chunk_actions.ndim != 3 or chunk_actions.shape[0] != self.num_envs:
            raise ValueError(
                "chunk_actions must have shape [num_envs, chunk_size, action_dim], "
                f"got {chunk_actions.shape} for num_envs={self.num_envs}."
            )

        if any(obs is None for obs in self._current_raw_obs):
            self.reset()

        chunk_size = int(chunk_actions.shape[1])
        rewards = np.zeros((self.num_envs, chunk_size), dtype=np.float32)
        terminations = np.zeros((self.num_envs, chunk_size), dtype=bool)
        truncations = np.zeros((self.num_envs, chunk_size), dtype=bool)
        robot_infos = [None] * self.num_envs

        for env_id in range(self.num_envs):
            if self._episode_truncated[env_id]:
                truncations[env_id, :] = True
                continue

            remaining_steps = self._max_episode_steps - int(self._elapsed_steps[env_id])
            if remaining_steps <= 0:
                truncations[env_id, :] = True
                self._episode_truncated[env_id] = True
                continue

            execute_size = min(chunk_size, remaining_steps)
            action_chunk = self._prepare_action_chunk(
                chunk_actions[env_id, :execute_size]
            )
            result = self._clients[env_id].chunk_step(action_chunk=action_chunk)
            self._current_raw_obs[env_id] = self._extract_observation(result)

            result_rewards = np.asarray(
                result.get("rewards", []),
                dtype=np.float32,
            ).reshape(-1)
            result_truncations = np.asarray(
                result.get("truncations", []),
                dtype=bool,
            ).reshape(-1)
            result_terminations = np.asarray(
                result.get("terminations", np.zeros(execute_size, dtype=bool)),
                dtype=bool,
            ).reshape(-1)
            if result_rewards.shape[0] != execute_size:
                raise ValueError(
                    "VLAC ARX single-arm chunk_step returned rewards with "
                    f"length {result_rewards.shape[0]}, expected {execute_size}."
                )
            if result_truncations.shape[0] != execute_size:
                raise ValueError(
                    "VLAC ARX single-arm chunk_step returned truncations with "
                    f"length {result_truncations.shape[0]}, expected {execute_size}."
                )
            if result_terminations.shape[0] != execute_size:
                raise ValueError(
                    "VLAC ARX single-arm chunk_step returned terminations with "
                    f"length {result_terminations.shape[0]}, expected {execute_size}."
                )
            executed_count = int(result.get("executed_count", execute_size))
            if executed_count < 1 or executed_count > execute_size:
                raise ValueError(
                    "VLAC ARX single-arm chunk_step returned invalid "
                    f"executed_count={executed_count} for execute_size={execute_size}."
                )

            rewards[env_id, :execute_size] = result_rewards
            terminations[env_id, :execute_size] = result_terminations
            truncations[env_id, :execute_size] = result_truncations

            self._elapsed_steps[env_id] += executed_count
            for reward in result_rewards[:executed_count]:
                self._record_step(env_id, float(reward))

            max_step_truncation = self._elapsed_steps[env_id] >= self._max_episode_steps
            server_termination = bool(result_terminations[:execute_size].any())
            server_truncation = bool(result_truncations[:execute_size].any())
            if server_termination:
                first_termination = int(np.argmax(result_terminations))
                terminations[env_id, first_termination:] = True
                self._episode_truncated[env_id] = True
            if server_truncation:
                first_truncation = int(np.argmax(result_truncations))
                truncations[env_id, first_truncation:] = True
                self._episode_truncated[env_id] = True
            if max_step_truncation:
                first_max_truncation = max(0, executed_count - 1)
                truncations[env_id, first_max_truncation:] = True
                self._episode_truncated[env_id] = True
            if execute_size < chunk_size:
                truncations[env_id, execute_size:] = True
                self._episode_truncated[env_id] = True

            robot_info = dict(result.get("info", {}))
            human_success = robot_info.get("human_success")
            if human_success is not None:
                self._human_labels[env_id] = 1 if bool(human_success) else 0
            if self._episode_truncated[env_id]:
                if server_termination:
                    finalize_reason = "operator_success"
                elif max_step_truncation:
                    finalize_reason = "max_episode_steps"
                elif server_truncation:
                    finalize_reason = "server_truncation"
                else:
                    finalize_reason = "truncated_chunk"
                try:
                    robot_info["finalize_episode"] = self._finalize_client_episode(
                        env_id,
                        reason=finalize_reason,
                    )
                    human_success = robot_info["finalize_episode"].get("human_success")
                    if human_success is not None:
                        self._human_labels[env_id] = 1 if bool(human_success) else 0
                except Exception as exc:  # noqa: BLE001 - keep the completed rollout.
                    logger.warning(
                        "Failed to finalize robot episode %d after %s: %s",
                        env_id,
                        finalize_reason,
                        exc,
                    )
                    robot_info["finalize_episode_error"] = str(exc)

            robot_infos[env_id] = robot_info

        episode_info = self._episode_info()

        return (
            self._wrap_current_obs(),
            rewards,
            terminations,
            truncations,
            {"robot_infos": robot_infos, "episode": episode_info},
        )

    def sample_action_space(self):
        num_action_chunks = int(self._cfg.get("num_action_chunks", 1))
        action_dim = self._action_dim
        if action_dim is None:
            action_dim = 14
        action_dim = int(action_dim)
        return np.zeros((self.num_envs, num_action_chunks, action_dim), dtype=np.float32)

    def close(self):
        for env_id, client in enumerate(getattr(self, "_clients", ())):
            try:
                self._finalize_client_episode(
                    env_id,
                    reason="env_server_close",
                )
            except Exception as exc:  # noqa: BLE001 - close every client regardless.
                logger.warning("Failed to finalize robot episode during close: %s", exc)
            finally:
                client.close()
        self._clients = []

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass

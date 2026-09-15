from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np
import torch
from openpi.models import model as _model
from openpi.models.pi0_config import Pi0Config
from openpi.models_pytorch.pi0_pytorch import PI0Pytorch, make_att_2d_masks

from vlarlkit_openpi.flow_noise import scale_flow_initial_noise
from vlarlkit_openpi.openpi_for_rl import OpenPi0ForRL


def _invert_euler_flow(
    target: torch.Tensor,
    velocity_fn,
    *,
    num_steps: int,
    fixed_point_iterations: int,
) -> torch.Tensor:
    if num_steps < 1 or fixed_point_iterations < 1:
        raise ValueError("Flow inversion steps and iterations must be positive.")

    delta = 1.0 / num_steps
    x_t = target
    for step in range(1, num_steps + 1):
        time = step / num_steps
        x_next = x_t
        estimate = x_next
        for _ in range(fixed_point_iterations):
            estimate = x_next + delta * velocity_fn(estimate, time)
        x_t = estimate
    return x_t


@dataclass(frozen=True)
class OpenPi0DSRLConfig(Pi0Config):
    config_name: str = "pi0_libero"
    num_images_in_input: int = 2
    flow_initial_noise_std: float = 1.0
    action_chunk: int = 5
    action_env_dim: int = 7
    num_steps: int = 10
    train_expert_only: bool = False
    # DSRL-specific
    dsrl_state_dim: int = 8
    dsrl_action_noise_dim: int = 32
    dsrl_num_q_heads: int = 10
    dsrl_image_latent_dim: int = 64
    dsrl_state_latent_dim: int = 64
    dsrl_hidden_dims: tuple = field(default_factory=lambda: (128, 128, 128))
    dsrl_action_magnitude: float = 1.0
    dsrl_obs_mode: str = "rl_token"
    dsrl_rl_token_pool: str = "mean"
    dsrl_use_dino: bool = True
    dsrl_dino_model: str = "facebook/dinov2-small"
    dsrl_dino_dim: int = 384
    dsrl_dino_source: str = "main"


class OpenPi0ForDSRL(OpenPi0ForRL):

    config: OpenPi0DSRLConfig

    @property
    def _no_split_modules(self) -> list[str]:
        # DSRL-specific float32 modules must be their own FSDP units
        # to avoid mixed-dtype flattening with the bfloat16 base model.
        dsrl_modules = [
            "GaussianPolicy", "CompactMultiQHead",
            "LightweightImageEncoder64", "CompactStateEncoder",
        ]
        if self.config.train_expert_only:
            return [
                "GemmaDecoderLayer",
                "SiglipVisionEmbeddings",
                "GemmaRMSNorm",
                "GemmaRotaryEmbedding",
            ] + dsrl_modules
        return [
            "GemmaMLP",
            "SiglipVisionEmbeddings",
            "GemmaRMSNorm",
            "GemmaRotaryEmbedding",
        ] + dsrl_modules

    def __init__(self, config: OpenPi0DSRLConfig):
        from vlarlkit.models.modules.compact_encoders import (
            CompactMultiQHead,
            CompactStateEncoder,
            LightweightImageEncoder64,
        )
        from vlarlkit.models.modules.gaussian_policy import GaussianPolicy

        # Bypass OpenPi0ForRL.__init__, call PI0Pytorch directly
        sample_actions_func = self.sample_actions
        PI0Pytorch.__init__(self, config)
        self.sample_actions = sample_actions_func
        self.global_step = 0

        # DSRL-specific modules
        _dsrl_dtype = torch.float32
        if config.dsrl_obs_mode not in {"compact", "rl_token"}:
            raise ValueError(
                f"Unknown DSRL obs mode: {config.dsrl_obs_mode!r}. "
                "Expected 'compact' or 'rl_token'."
            )
        if config.dsrl_rl_token_pool not in {"mean", "last"}:
            raise ValueError(
                f"Unknown DSRL rl token pool: {config.dsrl_rl_token_pool!r}. "
                "Expected 'mean' or 'last'."
            )
        if config.dsrl_dino_source not in {"main", "wrist", "main+wrist"}:
            raise ValueError(
                f"Unknown DSRL DINO source: {config.dsrl_dino_source!r}. "
                "Expected 'main', 'wrist', or 'main+wrist'."
            )
        self._rl_token_dim = 2048 if "pi05_" in config.config_name else 1024
        self.__dict__["_dino_model"] = None
        self.__dict__["_dino_processor"] = None

        if config.dsrl_obs_mode == "rl_token":
            dino_dim = self._dino_feature_dim() if config.dsrl_use_dino else 0
            dsrl_input_dim = self._rl_token_dim + config.dsrl_state_dim + dino_dim
            q_state_dim = dsrl_input_dim
            q_image_dim = 0
        else:
            dsrl_input_dim = config.dsrl_state_latent_dim + config.dsrl_image_latent_dim
            q_state_dim = config.dsrl_state_latent_dim
            q_image_dim = config.dsrl_image_latent_dim

        mag = config.dsrl_action_magnitude
        self.dsrl_action_noise_net = GaussianPolicy(
            input_dim=dsrl_input_dim,
            output_dim=config.dsrl_action_noise_dim,
            hidden_dims=config.dsrl_hidden_dims,
            low=-mag if mag != 1.0 else None,
            high=mag if mag != 1.0 else None,
            action_horizon=config.action_horizon,
        ).to(dtype=_dsrl_dtype)

        self.actor_image_encoder = LightweightImageEncoder64(
            num_images=1,
            latent_dim=config.dsrl_image_latent_dim,
            image_size=64,
        ).to(dtype=_dsrl_dtype)
        self.actor_state_encoder = CompactStateEncoder(
            state_dim=config.dsrl_state_dim,
            hidden_dim=config.dsrl_state_latent_dim,
        ).to(dtype=_dsrl_dtype)
        self.critic_image_encoder = LightweightImageEncoder64(
            num_images=1,
            latent_dim=config.dsrl_image_latent_dim,
            image_size=64,
        ).to(dtype=_dsrl_dtype)
        self.critic_state_encoder = CompactStateEncoder(
            state_dim=config.dsrl_state_dim,
            hidden_dim=config.dsrl_state_latent_dim,
        ).to(dtype=_dsrl_dtype)
        self.q_head = CompactMultiQHead(
            state_dim=q_state_dim,
            image_dim=q_image_dim,
            action_dim=config.dsrl_action_noise_dim,
            hidden_dims=config.dsrl_hidden_dims,
            num_q_heads=config.dsrl_num_q_heads,
            output_dim=1,
        ).to(dtype=_dsrl_dtype)

        from vlarlkit.models.modules.image_augmentation import ColorJitter, RandomCrop
        self._augmentations = [RandomCrop(pad=4), ColorJitter()]

        if config.dsrl_obs_mode == "rl_token":
            for module in (
                self.actor_image_encoder,
                self.actor_state_encoder,
                self.critic_image_encoder,
                self.critic_state_encoder,
            ):
                module.requires_grad_(False)

        for name, module in self.named_modules():
            path_parts = name.split(".")
            setattr(module, "_fsdp_wrap_name", path_parts[-1] if path_parts else name)

    def forward(self, forward_type="actor", **kwargs):
        if forward_type == "actor":
            return self.actor_forward(**kwargs)
        elif forward_type == "critic":
            return self.critic_forward(**kwargs)
        elif forward_type == "actor_critic":
            actions, log_probs, _ = self.actor_forward(**kwargs)
            q_values = self.critic_forward(
                obs=kwargs.get("obs"), actions=actions,
                detach_encoder=kwargs.get("detach_encoder", False),
                aug_img=kwargs.get("aug_img", False),
            )
            return actions, log_probs, q_values
        else:
            raise ValueError(f"Unknown forward_type: {forward_type}")

    def predict_action_batch(
        self,
        env_obs,
        mode: Literal["train", "eval"] = "train",
        **kwargs,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        to_process_obs = self.obs_processor(env_obs)
        processed_obs = self.input_transform(to_process_obs, transpose=False)
        processed_obs = self.precision_processor(processed_obs)
        observation = _model.Observation.from_dict(processed_obs)

        dino_embedding = None
        if self.config.dsrl_use_dino:
            dino_embedding = self._compute_dino_embedding(env_obs)

        # SAC agent outputs noise
        if self.config.dsrl_obs_mode == "rl_token":
            flow_context = self._build_flow_context(observation)
            dsrl_obs = {
                "rl_token": flow_context["rl_token"],
                "states": env_obs["states"],
            }
            if dino_embedding is not None:
                dsrl_obs["dino_embedding"] = dino_embedding
        else:
            flow_context = None
            dsrl_obs = {"images": [env_obs["main_images"]], "states": env_obs["states"]}
            if dino_embedding is not None:
                dsrl_obs["dino_embedding"] = dino_embedding
        noise_actions, noise_logprob, _ = self.actor_forward(
            obs=dsrl_obs, aug_img=False, mode=mode
        )

        # Use noise to steer frozen Pi0 denoising
        if flow_context is None:
            outputs = self.sample_actions(observation, noise=noise_actions)
        else:
            outputs = self._denoise_with_flow_context(flow_context, noise_actions)

        # Extract real actions for env
        actions = self.output_transform(
            {"actions": outputs["actions"], "state": observation.state}
        )["actions"].numpy()
        actions = actions[:, : self.config.action_chunk]

        forward_inputs = {
            "action": noise_actions,
        }
        if self.config.dsrl_obs_mode == "rl_token":
            forward_inputs["rl_token"] = flow_context["rl_token"]
        if dino_embedding is not None:
            forward_inputs["dino_embedding"] = dino_embedding
        result = {
            "prev_logprobs": noise_logprob,
            "prev_values": None,
            "forward_inputs": forward_inputs,
        }
        return actions, result

    def predict_base_action_batch(
        self,
        env_obs,
        mode: Literal["train", "eval"] = "eval",
        **kwargs,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        del mode, kwargs
        to_process_obs = self.obs_processor(env_obs)
        processed_obs = self.input_transform(to_process_obs, transpose=False)
        processed_obs = self.precision_processor(processed_obs)
        observation = _model.Observation.from_dict(processed_obs)

        batch_size = observation.state.shape[0]
        noise = scale_flow_initial_noise(
            self.sample_noise(
                (
                    batch_size,
                    self.config.action_horizon,
                    self.config.action_dim,
                ),
                observation.state.device,
            ),
            self.config.flow_initial_noise_std,
        )
        outputs = self.sample_actions(observation, noise=noise)
        actions = self.output_transform(
            {"actions": outputs["actions"], "state": observation.state}
        )["actions"].numpy()
        actions = actions[:, : self.config.action_chunk]

        forward_inputs = {"action": noise}
        if self.config.dsrl_obs_mode == "rl_token":
            forward_inputs["rl_token"] = outputs["rl_token"]
        if self.config.dsrl_use_dino:
            forward_inputs["dino_embedding"] = self._compute_dino_embedding(env_obs)
        return actions, {
            "prev_logprobs": None,
            "prev_values": None,
            "forward_inputs": forward_inputs,
        }

    @torch.no_grad()
    def encode_expert_action_batch(
        self,
        env_obs,
        expert_actions: np.ndarray,
        *,
        fixed_point_iterations: int = 8,
    ) -> tuple[np.ndarray, dict[str, torch.Tensor]]:
        expert_actions = np.asarray(expert_actions, dtype=np.float32)
        expected_shape = (
            len(env_obs["states"]),
            self.config.action_horizon,
            self.config.action_env_dim,
        )
        if expert_actions.shape != expected_shape:
            raise ValueError(
                f"Expected expert actions shaped {expected_shape}, "
                f"got {expert_actions.shape}."
            )

        transform_inputs = self.obs_processor(env_obs)
        # DeltaActions mutates its action array in place.
        transform_inputs["actions"] = expert_actions.copy()
        processed_obs = self.input_transform(transform_inputs, transpose=False)
        processed_obs = self.precision_processor(processed_obs)
        observation = _model.Observation.from_dict(processed_obs)
        target_actions = processed_obs["actions"].to(
            device=self.action_in_proj.weight.device,
            dtype=self.action_in_proj.weight.dtype,
        )
        flow_context = self._build_flow_context(observation)

        def velocity_fn(x_t: torch.Tensor, time: float) -> torch.Tensor:
            timestep = torch.full(
                (x_t.shape[0],),
                time,
                device=x_t.device,
                dtype=torch.float32,
            )
            suffix_out = self.get_suffix_out(
                flow_context["state"],
                flow_context["prefix_pad_masks"],
                flow_context["past_key_values"],
                x_t,
                timestep,
            )
            return self.action_out_proj(suffix_out)

        latent = _invert_euler_flow(
            target_actions,
            velocity_fn,
            num_steps=self.config.num_steps,
            fixed_point_iterations=fixed_point_iterations,
        )
        latent = latent.mean(dim=1, keepdim=True)
        magnitude = float(self.config.dsrl_action_magnitude)
        latent = latent.clamp(-magnitude, magnitude)
        latent = latent.repeat(1, self.config.action_horizon, 1)

        reconstructed = self._denoise_with_flow_context(
            flow_context, latent
        )["actions"]
        reconstructed = self.output_transform(
            {"actions": reconstructed, "state": observation.state}
        )["actions"].numpy()
        forward_inputs = {
            "action": latent,
            "rl_token": flow_context["rl_token"],
        }
        if self.config.dsrl_use_dino:
            forward_inputs["dino_embedding"] = self._compute_dino_embedding(
                env_obs
            )
        return reconstructed, forward_inputs

    @torch.no_grad()
    def sample_actions(
        self,
        observation: _model.Observation,
        noise=None,
        **kwargs,
    ) -> dict[str, torch.Tensor]:
        """Pure ODE denoising — no SDE, no chains/logprobs tracking."""
        bsize = observation.state.shape[0]
        device = observation.state.device
        num_steps = self.config.num_steps

        if noise is None:
            actions_shape = (bsize, self.config.action_horizon, self.config.action_dim)
            noise = scale_flow_initial_noise(
                self.sample_noise(actions_shape, device),
                self.config.flow_initial_noise_std,
            )
        else:
            noise = noise.to(self.action_in_proj.weight.dtype)

        flow_context = self._build_flow_context(observation)
        outputs = self._denoise_with_flow_context(flow_context, noise)
        outputs["rl_token"] = flow_context["rl_token"]
        return outputs

    def extract_rl_token(self, prefix_output):
        if "pi05_" in self.config.config_name:
            lang_token_len = 200
        elif "pi0_" in self.config.config_name:
            lang_token_len = 48
        else:
            raise ValueError(f"Unknown config_name: {self.config.config_name!r}")

        if self.config.dsrl_rl_token_pool == "last":
            return prefix_output[:, -1, :].to(dtype=torch.float32)

        prefix_mask = (
            [True] * 256 * self.config.num_images_in_input
            + [False] * 256 * (3 - self.config.num_images_in_input)
            + [True] * lang_token_len
        )
        rl_token = prefix_output[:, prefix_mask, :]
        return rl_token.mean(dim=1, keepdim=False).to(dtype=torch.float32)

    def _build_flow_context(self, observation: _model.Observation) -> dict[str, Any]:
        images, img_masks, lang_tokens, lang_masks, state = (
            self._preprocess_observation(observation, train=False)
        )

        prefix_embs, prefix_pad_masks, prefix_att_masks = self.embed_prefix(
            images, img_masks, lang_tokens, lang_masks
        )
        prefix_att_2d_masks = make_att_2d_masks(prefix_pad_masks, prefix_att_masks)
        prefix_position_ids = torch.cumsum(prefix_pad_masks, dim=1) - 1

        prefix_att_2d_masks_4d = self._prepare_attention_masks_4d(prefix_att_2d_masks)
        self.paligemma_with_expert.paligemma.language_model.config._attn_implementation = "eager"  # noqa: SLF001

        (prefix_output, _), past_key_values = self.paligemma_with_expert.forward(
            attention_mask=prefix_att_2d_masks_4d,
            position_ids=prefix_position_ids,
            past_key_values=None,
            inputs_embeds=[prefix_embs, None],
            use_cache=True,
        )
        rl_token = self.extract_rl_token(prefix_output)
        return {
            "state": state,
            "prefix_pad_masks": prefix_pad_masks,
            "past_key_values": past_key_values,
            "rl_token": rl_token,
        }

    def _denoise_with_flow_context(
        self, flow_context: dict[str, Any], noise: torch.Tensor
    ) -> dict[str, torch.Tensor]:
        bsize = noise.shape[0]
        device = noise.device
        num_steps = self.config.num_steps

        # Pure Euler ODE steps
        timesteps = torch.linspace(1, 1 / num_steps, num_steps, device=device)
        timesteps = torch.cat([timesteps, torch.tensor([0.0], device=device)])
        x_t = noise

        for idx in range(num_steps):
            t_input = timesteps[idx].expand(bsize)
            delta = timesteps[idx] - timesteps[idx + 1]
            suffix_out = self.get_suffix_out(
                flow_context["state"],
                flow_context["prefix_pad_masks"],
                flow_context["past_key_values"],
                x_t,
                t_input,
            )
            v_t = self.action_out_proj(suffix_out)
            x_t = x_t - v_t * delta

        return {"actions": x_t}

    def freeze_vlm(self):
        super().freeze_vlm()
        # DSRL: also freeze gemma_expert and projection layers
        if self.config.train_expert_only:
            self.paligemma_with_expert.gemma_expert.eval()
            for params in self.paligemma_with_expert.gemma_expert.parameters():
                params.requires_grad = False

            if self.pi05:
                projection_names = [
                    "action_in_proj", "action_out_proj",
                    "time_mlp_in", "time_mlp_out",
                ]
            else:
                projection_names = [
                    "action_in_proj", "action_out_proj",
                    "state_proj", "action_time_mlp",
                ]
            for name, param in self.named_parameters():
                if any(proj_name in name for proj_name in projection_names):
                    param.requires_grad = False

    def actor_forward(self, obs=None, aug_img=False, **kwargs):
        if obs is None:
            obs = kwargs.get("obs", {})

        if self.config.dsrl_obs_mode == "rl_token":
            features = self._build_rl_token_features(obs)
            mode = kwargs.get("mode", "train")
            deterministic = mode == "eval"
            action_noise, logprobs = self.dsrl_action_noise_net(
                features, deterministic=deterministic
            )
            return action_noise, logprobs, None

        if "images" not in obs:
            if "main_images" in obs:
                obs = {"images": [obs["main_images"]], "states": obs["states"]}
            else:
                raise ValueError(f"Invalid obs format: {obs.keys()}")

        images = self._preprocess_dsrl_images(obs["images"], aug_img=aug_img)
        states = self._preprocess_states(obs["states"])

        _p = next(self.actor_image_encoder.parameters())
        device, _dtype = _p.device, _p.dtype
        images = images.to(device=device, dtype=_dtype)
        states = states.to(device=device, dtype=_dtype)

        image_features = self.actor_image_encoder(images)
        state_features = self.actor_state_encoder(states)
        features = torch.cat([state_features, image_features], dim=-1)

        mode = kwargs.get("mode", "train")
        deterministic = mode == "eval"
        action_noise, logprobs = self.dsrl_action_noise_net(
            features, deterministic=deterministic
        )

        return action_noise, logprobs, None

    def critic_forward(self, obs=None, actions=None, detach_encoder=False, aug_img=False, **kwargs):
        if obs is None:
            obs = kwargs.get("obs", {})
        if actions is None:
            actions = kwargs.get("actions")

        if self.config.dsrl_obs_mode == "rl_token":
            features = self._build_rl_token_features(obs)
            if detach_encoder:
                features = features.detach()
            _p = next(self.q_head.parameters())
            actions = actions.to(device=_p.device, dtype=_p.dtype)
            if actions.dim() == 3:
                actions = actions[:, 0, :]
            image_features = features.new_empty((features.shape[0], 0))
            return self.q_head(features, image_features, actions)

        if "images" not in obs:
            if "main_images" in obs:
                obs = {"images": [obs["main_images"]], "states": obs["states"]}
            else:
                raise ValueError(f"Invalid obs format: {obs.keys()}")

        images = self._preprocess_dsrl_images(obs["images"], aug_img=aug_img)
        states = self._preprocess_states(obs["states"])

        _p = next(self.critic_image_encoder.parameters())
        device, _dtype = _p.device, _p.dtype
        images = images.to(device=device, dtype=_dtype)
        states = states.to(device=device, dtype=_dtype)
        actions = actions.to(device=device, dtype=_dtype)

        image_features = self.critic_image_encoder(images)
        state_features = self.critic_state_encoder(states)

        if detach_encoder:
            image_features = image_features.detach()
            state_features = state_features.detach()

        if actions.dim() == 3:
            actions = actions[:, 0, :]

        q_values = self.q_head(state_features, image_features, actions)
        return q_values

    def _build_rl_token_features(self, obs: dict[str, Any]) -> torch.Tensor:
        if "rl_token" not in obs:
            raise ValueError(f"DSRL rl_token mode requires obs['rl_token']; got {obs.keys()}")

        _p = next(self.dsrl_action_noise_net.parameters())
        device, dtype = _p.device, _p.dtype
        rl_token = obs["rl_token"]
        if not isinstance(rl_token, torch.Tensor):
            rl_token = torch.from_numpy(rl_token)
        rl_token = rl_token.to(device=device, dtype=dtype)

        states = self._preprocess_states(obs["states"]).to(device=device, dtype=dtype)
        features = [rl_token, states]

        if self.config.dsrl_use_dino:
            dino_embedding = obs.get("dino_embedding")
            if dino_embedding is None:
                raise ValueError("DSRL DINO mode requires obs['dino_embedding'].")
            if not isinstance(dino_embedding, torch.Tensor):
                dino_embedding = torch.from_numpy(dino_embedding)
            features.append(dino_embedding.to(device=device, dtype=dtype))

        return torch.cat(features, dim=-1)

    def _dino_feature_dim(self) -> int:
        multiplier = 2 if self.config.dsrl_dino_source == "main+wrist" else 1
        return int(self.config.dsrl_dino_dim) * multiplier

    @torch.no_grad()
    def _compute_dino_embedding(self, env_obs: dict[str, Any]) -> torch.Tensor:
        self._ensure_dino()

        embeddings = [
            self._compute_single_dino_embedding(images)
            for images in self._select_dino_images(env_obs)
        ]
        return torch.cat(embeddings, dim=-1)

    def _select_dino_images(self, env_obs: dict[str, Any]) -> list[Any]:
        if self.config.dsrl_dino_source == "main":
            return [env_obs["main_images"]]
        if self.config.dsrl_dino_source == "wrist":
            return [self._get_wrist_images(env_obs)]
        return [env_obs["main_images"], self._get_wrist_images(env_obs)]

    @staticmethod
    def _get_wrist_images(env_obs: dict[str, Any]) -> Any:
        if "wrist_image" in env_obs:
            return env_obs["wrist_image"]
        if "wrist_images" in env_obs:
            return env_obs["wrist_images"]
        raise ValueError("DINO wrist source requires env_obs['wrist_image'].")

    def _compute_single_dino_embedding(self, images: Any) -> torch.Tensor:
        if isinstance(images, torch.Tensor):
            images_cpu = images.detach().cpu()
            if images_cpu.dim() == 5:
                images_cpu = images_cpu[:, 0]
            if images_cpu.dim() == 3:
                images_cpu = images_cpu.unsqueeze(0)
            if images_cpu.shape[-1] == 3:
                image_list = [img.numpy() for img in images_cpu]
            else:
                image_list = [img.permute(1, 2, 0).numpy() for img in images_cpu]
        else:
            arr = np.asarray(images)
            if arr.ndim == 5:
                arr = arr[:, 0]
            if arr.ndim == 3:
                arr = arr[None]
            image_list = [img for img in arr]

        device = next(self.dsrl_action_noise_net.parameters()).device
        processed = self._dino_processor(images=image_list, return_tensors="pt")
        pixel_values = processed["pixel_values"].to(device=device)
        outputs = self._dino_model(pixel_values=pixel_values)
        if hasattr(outputs, "pooler_output") and outputs.pooler_output is not None:
            embedding = outputs.pooler_output
        else:
            embedding = outputs.last_hidden_state[:, 0]
        if embedding.shape[-1] != self.config.dsrl_dino_dim:
            raise ValueError(
                "DINO embedding dim mismatch: "
                f"got {embedding.shape[-1]}, expected {self.config.dsrl_dino_dim}."
            )
        return embedding.to(dtype=torch.float32)

    def _ensure_dino(self) -> None:
        if self.__dict__.get("_dino_model") is not None:
            return

        from transformers import AutoImageProcessor, AutoModel

        device = next(self.dsrl_action_noise_net.parameters()).device
        processor = AutoImageProcessor.from_pretrained(self.config.dsrl_dino_model)
        model = AutoModel.from_pretrained(self.config.dsrl_dino_model).to(device)
        model.eval()
        for param in model.parameters():
            param.requires_grad = False
        self.__dict__["_dino_processor"] = processor
        self.__dict__["_dino_model"] = model

    def _preprocess_dsrl_images(self, images, aug_img=False):
        import torch.nn.functional as F

        agentview_img = images[0] if isinstance(images, list) else images

        if not isinstance(agentview_img, torch.Tensor):
            agentview_img = torch.from_numpy(agentview_img)

        # NHWC -> NCHW
        if agentview_img.shape[-1] == 3:
            agentview_img = agentview_img.permute(0, 3, 1, 2)

        # Normalize to [0, 1]
        if agentview_img.dtype == torch.uint8:
            agentview_img = agentview_img.float() / 255.0
        else:
            if agentview_img.min() < 0:
                agentview_img = (agentview_img + 1.0) / 2.0
        agentview_img = agentview_img.clamp(0.0, 1.0)

        resized_img = F.interpolate(
            agentview_img, size=(64, 64), mode="bilinear", align_corners=False,
        )

        # Data augmentation (operates on [0, 1] range)
        if aug_img:
            for aug in self._augmentations:
                resized_img = aug(resized_img)

        # [0, 1] -> [-1, 1]
        resized_img = resized_img * 2.0 - 1.0
        # [B, C, 64, 64] -> [B, 1, C, 64, 64]
        resized_img = resized_img.unsqueeze(1)
        return resized_img

    def _preprocess_states(self, states):
        if not isinstance(states, torch.Tensor):
            states = torch.from_numpy(states)
        if states.dim() > 2:
            states = states.reshape(states.shape[0], -1)
        return states.float()

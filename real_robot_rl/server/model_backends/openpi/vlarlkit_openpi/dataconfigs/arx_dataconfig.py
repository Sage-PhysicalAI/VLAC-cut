import dataclasses
import pathlib
from typing import ClassVar

import einops
import numpy as np
from openpi import transforms
from openpi.models import model
from openpi.training.config import DataConfig, DataConfigFactory, ModelTransformFactory
from typing_extensions import override


def _parse_image(image) -> np.ndarray:
    image = np.asarray(image)
    if np.issubdtype(image.dtype, np.floating):
        if image.size > 0 and image.max() <= 1.0:
            image = image * 255.0
        image = np.clip(image, 0, 255).astype(np.uint8)
    elif image.dtype != np.uint8:
        image = np.clip(image, 0, 255).astype(np.uint8)
    if (
        image.ndim == 3
        and image.shape[0] in (1, 3, 4)
        and image.shape[-1] not in (1, 3, 4)
    ):
        image = einops.rearrange(image, "c h w -> h w c")
    if image.ndim != 3:
        raise ValueError(f"Expected image with shape [H, W, C], got {image.shape}.")
    if image.shape[-1] == 4:
        image = image[..., :3]
    if image.shape[-1] != 3:
        raise ValueError(f"Expected RGB image, got {image.shape}.")
    return np.ascontiguousarray(image)


@dataclasses.dataclass(frozen=True)
class ARXInputs(transforms.DataTransformFn):
    model_type: model.ModelType

    _padded_dim: int = 32
    _state_dim: int = 7
    _action_dim: int = 7

    _camera_aliases: ClassVar[dict[str, tuple[str, ...]]] = {
        "front": (
            "observation.images.front",
            "observation/front_image",
            "observation/image",
        ),
        "wrist": (
            "observation.images.wrist",
            "observation/wrist_image",
            "observation/left_wrist_image",
        ),
        "bird": (
            "observation.images.bird",
            "observation/wrist_image",
            "observation/bird_image",
            "observation/right_wrist_image",
        ),
    }

    def _extract_state(self, data: dict) -> np.ndarray:
        state = np.asarray(data["observation/state"], dtype=np.float32).reshape(-1)
        if state.shape[0] == self._padded_dim:
            return state
        if state.shape[0] >= 27:
            state = np.concatenate([state[:6], state[24:25]], axis=0)
        elif state.shape[0] >= self._state_dim:
            state = state[: self._state_dim]
        else:
            raise ValueError(
                f"Expected ARX state with at least 7 dims, got {state.shape}."
            )

        padded_state = np.zeros(self._padded_dim, dtype=np.float32)
        padded_state[: self._state_dim] = state
        return padded_state

    def _extract_wrist_stack_image(self, data: dict, index: int) -> np.ndarray | None:
        wrist_images = data.get("observation/wrist_image", None)
        if wrist_images is None:
            return None
        wrist_images = np.asarray(wrist_images)
        if wrist_images.ndim == 4 and wrist_images.shape[0] > index:
            return _parse_image(wrist_images[index])
        if wrist_images.ndim == 3 and index == 0:
            return _parse_image(wrist_images)
        return None

    def _extract_camera(self, data: dict, name: str) -> np.ndarray | None:
        for key in self._camera_aliases[name]:
            if key not in data:
                continue
            if key == "observation/wrist_image":
                index = 0 if name == "wrist" else 1
                image = self._extract_wrist_stack_image(data, index)
                if image is not None:
                    return image
                continue
            return _parse_image(data[key])
        return None

    def _camera_slots(self) -> tuple[tuple[str, str], ...]:
        if self.model_type in (model.ModelType.PI0, model.ModelType.PI05):
            return (
                ("base_0_rgb", "front"),
                ("left_wrist_0_rgb", "wrist"),
                ("right_wrist_0_rgb", "bird"),
            )
        if self.model_type == model.ModelType.PI0_FAST:
            return (
                ("base_0_rgb", "front"),
                ("base_1_rgb", "bird"),
                ("wrist_0_rgb", "wrist"),
            )
        raise ValueError(f"Unsupported model type: {self.model_type}")

    def _extract_images(
        self, data: dict
    ) -> tuple[dict[str, np.ndarray], dict[str, np.bool_]]:
        cameras = {
            name: self._extract_camera(data, name)
            for name in ("front", "wrist", "bird")
        }
        template = next((image for image in cameras.values() if image is not None), None)
        if template is None:
            raise ValueError("ARX input requires at least one camera image.")

        images = {}
        image_masks = {}
        zero_image = np.zeros_like(template)
        for slot_name, camera_name in self._camera_slots():
            image = cameras[camera_name]
            images[slot_name] = zero_image if image is None else image
            image_masks[slot_name] = np.bool_(image is not None)
        return images, image_masks

    def _pad_actions(self, actions: np.ndarray) -> np.ndarray:
        actions = np.asarray(actions, dtype=np.float32)
        if actions.shape[-1] == self._padded_dim:
            return actions
        if actions.shape[-1] != self._action_dim:
            raise ValueError(
                f"Expected ARX actions with dim {self._action_dim} or {self._padded_dim}, "
                f"got {actions.shape}."
            )
        padded_actions = np.zeros(
            (*actions.shape[:-1], self._padded_dim), dtype=np.float32
        )
        padded_actions[..., : self._action_dim] = actions
        return padded_actions

    def __call__(self, data: dict) -> dict:
        images, image_masks = self._extract_images(data)
        inputs = {
            "state": self._extract_state(data),
            "image": images,
            "image_mask": image_masks,
        }
        if "actions" in data:
            inputs["actions"] = self._pad_actions(data["actions"])
        if "prompt" in data:
            prompt = data["prompt"]
            if isinstance(prompt, bytes):
                prompt = prompt.decode("utf-8")
            inputs["prompt"] = prompt
        return inputs


@dataclasses.dataclass(frozen=True)
class ARXOutputs(transforms.DataTransformFn):
    action_dim: int = 7
    freeze_gripper: bool = False

    def __call__(self, data: dict) -> dict:
        actions = np.asarray(data["actions"], dtype=np.float32)[..., : self.action_dim]
        if self.freeze_gripper:
            actions[..., 6:] = 0.0
        return {"actions": actions}


@dataclasses.dataclass(frozen=True)
class ARXTubeInputs(transforms.DataTransformFn):
    model_type: model.ModelType

    _padded_dim: int = 32
    _state_dim: int = 7
    _action_dim: int = 7
    _source_action_dim: int = 9
    _action_indices: ClassVar[tuple[int, ...]] = (0, 1, 2, 3, 4, 5, 8)

    def _extract_state(self, data: dict) -> np.ndarray:
        state = np.asarray(data["observation/state"], dtype=np.float32).reshape(-1)
        if state.shape[0] == self._padded_dim:
            return state
        if state.shape[0] < self._state_dim:
            raise ValueError(
                f"Expected ARX tube state with at least {self._state_dim} dims, "
                f"got {state.shape}."
            )
        state = state[: self._state_dim]
        padded_state = np.zeros(self._padded_dim, dtype=np.float32)
        padded_state[: self._state_dim] = state
        return padded_state

    def _extract_wrist_image(self, data: dict) -> np.ndarray:
        wrist_image = data.get("observation/wrist_image", None)
        if wrist_image is None:
            camera_images = data.get("observation.images.wrist", None)
            if camera_images is not None:
                return _parse_image(camera_images)
            raise ValueError("ARX tube input requires a wrist image.")

        wrist_image = np.asarray(wrist_image)
        if wrist_image.ndim == 4:
            wrist_image = wrist_image[0]
        return _parse_image(wrist_image)

    def _extract_images(
        self, data: dict
    ) -> tuple[dict[str, np.ndarray], dict[str, np.bool_]]:
        base_image = data.get("observation/image", None)
        if base_image is None:
            base_image = data.get("observation.images.front", None)
        if base_image is None:
            raise ValueError("ARX tube input requires a base image.")

        base_image = _parse_image(base_image)
        wrist_image = self._extract_wrist_image(data)

        if self.model_type in (model.ModelType.PI0, model.ModelType.PI05):
            return (
                {
                    "base_0_rgb": base_image,
                    "left_wrist_0_rgb": wrist_image,
                    "right_wrist_0_rgb": np.zeros_like(base_image),
                },
                {
                    "base_0_rgb": np.True_,
                    "left_wrist_0_rgb": np.True_,
                    "right_wrist_0_rgb": np.False_,
                },
            )
        if self.model_type == model.ModelType.PI0_FAST:
            return (
                {
                    "base_0_rgb": base_image,
                    "base_1_rgb": np.zeros_like(base_image),
                    "wrist_0_rgb": wrist_image,
                },
                {
                    "base_0_rgb": np.True_,
                    "base_1_rgb": np.False_,
                    "wrist_0_rgb": np.True_,
                },
            )
        raise ValueError(f"Unsupported model type: {self.model_type}")

    def _pad_actions(self, actions: np.ndarray) -> np.ndarray:
        actions = np.asarray(actions, dtype=np.float32)
        if actions.shape[-1] == self._padded_dim:
            return actions
        if actions.shape[-1] == self._source_action_dim:
            actions = actions[..., self._action_indices]
        elif actions.shape[-1] != self._action_dim:
            raise ValueError(
                f"Expected ARX tube actions with dim {self._source_action_dim}, "
                f"{self._action_dim}, or {self._padded_dim}, got {actions.shape}."
            )

        padded_actions = np.zeros(
            (*actions.shape[:-1], self._padded_dim), dtype=np.float32
        )
        padded_actions[..., : self._action_dim] = actions
        return padded_actions

    def __call__(self, data: dict) -> dict:
        images, image_masks = self._extract_images(data)
        inputs = {
            "state": self._extract_state(data),
            "image": images,
            "image_mask": image_masks,
        }
        if "actions" in data:
            inputs["actions"] = self._pad_actions(data["actions"])
        if "prompt" in data:
            prompt = data["prompt"]
            if isinstance(prompt, bytes):
                prompt = prompt.decode("utf-8")
            inputs["prompt"] = prompt
        return inputs


@dataclasses.dataclass(frozen=True)
class LeRobotARXDataConfig(DataConfigFactory):
    default_prompt: str | None = None
    extra_delta_transform: bool = False
    freeze_gripper: bool = False

    @override
    def create(
        self, assets_dirs: pathlib.Path, model_config: model.BaseModelConfig
    ) -> DataConfig:
        repack_transform = transforms.Group(
            inputs=[
                transforms.RepackTransform(
                    {
                        "observation/state": "observation.state",
                        "observation.images.front": "observation.images.front",
                        "observation.images.wrist": "observation.images.wrist",
                        "observation.images.bird": "observation.images.bird",
                        "actions": "action",
                        "prompt": "prompt",
                    }
                )
            ]
        )

        data_transforms = transforms.Group(
            inputs=[ARXInputs(model_type=model_config.model_type)],
            outputs=[ARXOutputs(freeze_gripper=self.freeze_gripper)],
        )

        if self.extra_delta_transform:
            delta_action_mask = np.array([True] * 6 + [False] + [False] * 25)
            data_transforms = data_transforms.push(
                inputs=[transforms.DeltaActions(delta_action_mask)],
                outputs=[transforms.AbsoluteActions(delta_action_mask)],
            )

        model_transforms = ModelTransformFactory(default_prompt=self.default_prompt)(
            model_config
        )

        return dataclasses.replace(
            self.create_base_config(assets_dirs, model_config),
            repack_transforms=repack_transform,
            data_transforms=data_transforms,
            model_transforms=model_transforms,
            action_sequence_keys=("action",),
        )


@dataclasses.dataclass(frozen=True)
class LeRobotARXTubeDataConfig(DataConfigFactory):
    default_prompt: str | None = None
    extra_delta_transform: bool = False
    freeze_gripper: bool = False

    @override
    def create(
        self, assets_dirs: pathlib.Path, model_config: model.BaseModelConfig
    ) -> DataConfig:
        repack_transform = transforms.Group(
            inputs=[
                transforms.RepackTransform(
                    {
                        "observation/image": "image",
                        "observation/wrist_image": "wrist_image",
                        "observation/state": "state",
                        "actions": "actions",
                        "prompt": "prompt",
                    }
                )
            ]
        )

        data_transforms = transforms.Group(
            inputs=[ARXTubeInputs(model_type=model_config.model_type)],
            outputs=[ARXOutputs(freeze_gripper=self.freeze_gripper)],
        )

        if self.extra_delta_transform:
            delta_action_mask = np.array([True] * 6 + [False] + [False] * 25)
            data_transforms = data_transforms.push(
                inputs=[transforms.DeltaActions(delta_action_mask)],
                outputs=[transforms.AbsoluteActions(delta_action_mask)],
            )

        model_transforms = ModelTransformFactory(default_prompt=self.default_prompt)(
            model_config
        )

        return dataclasses.replace(
            self.create_base_config(assets_dirs, model_config),
            repack_transforms=repack_transform,
            data_transforms=data_transforms,
            model_transforms=model_transforms,
            action_sequence_keys=("actions",),
        )

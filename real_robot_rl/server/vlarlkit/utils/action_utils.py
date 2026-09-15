import numpy as np
import torch


def prepare_actions_for_maniskill(
    raw_chunk_actions,
    num_action_chunks,
    action_dim,
    action_scale,
    policy,
    action_mode="legacy",
) -> np.ndarray:
    raw_chunk_actions = np.asarray(raw_chunk_actions)
    if raw_chunk_actions.ndim != 3 or raw_chunk_actions.shape[-1] != action_dim:
        raise ValueError(
            "ManiSkill actions must have shape [batch, chunk, action_dim], "
            f"got {raw_chunk_actions.shape}."
        )
    if raw_chunk_actions.shape[1] < num_action_chunks:
        raise ValueError(
            f"Policy returned {raw_chunk_actions.shape[1]} actions, "
            f"but {num_action_chunks} are required."
        )
    raw_chunk_actions = raw_chunk_actions[:, :num_action_chunks].copy()

    if action_mode == "panda_joint_pos":
        raw_chunk_actions[..., 7] = (
            2.0 * np.clip(raw_chunk_actions[..., 7], 0.0, 1.0) - 1.0
        )
        return raw_chunk_actions.astype(np.float32, copy=False)
    if action_mode == "arx_chunk_start_delta":
        arm_actions = raw_chunk_actions[..., :6]
        per_step_arm_actions = np.diff(
            arm_actions,
            axis=1,
            prepend=np.zeros_like(arm_actions[:, :1]),
        )
        raw_chunk_actions[..., :6] = np.clip(
            per_step_arm_actions * action_scale,
            -1.0,
            1.0,
        )
        raw_chunk_actions[..., 6] = np.where(
            raw_chunk_actions[..., 6] > 0.5,
            1.0,
            -1.0,
        )
        return raw_chunk_actions.astype(np.float32, copy=False)
    if action_mode != "legacy":
        raise ValueError(f"Unknown ManiSkill action_mode: {action_mode!r}")

    if policy and "panda" in policy:
        return raw_chunk_actions.astype(np.float32, copy=False)
    # TODO only suitable for action_dim = 7
    reshaped_actions = raw_chunk_actions.reshape(-1, action_dim)
    batch_size = reshaped_actions.shape[0]
    raw_actions = {
        "world_vector": np.array(reshaped_actions[:, :3]),
        "rotation_delta": np.array(reshaped_actions[:, 3:6]),
        "open_gripper": np.array(
            reshaped_actions[:, 6:7]
        ),  # range [0, 1]; 1 = open; 0 = close
    }

    # process raw_action to obtain the action to be sent to the maniskill2 environment
    actions = {}
    actions["world_vector"] = raw_actions["world_vector"] * action_scale  # [B, 3]
    actions["rot_axangle"] = raw_actions["rotation_delta"] * action_scale  # [B, 3]

    if policy == "google_robot":
        raise NotImplementedError
    elif policy == "widowx_bridge":
        actions["gripper"] = 2.0 * (raw_actions["open_gripper"] > 0.5) - 1.0  # [B, 1]
    elif policy == "panda_wristcam":
        actions["gripper"] = 2.0 * (raw_actions["open_gripper"] > 0.5) - 1.0  # [B, 1]

    actions["terminate_episode"] = np.array([0.0] * batch_size).reshape(-1, 1)  # [B, 1]

    actions = {k: torch.tensor(v, dtype=torch.float32) for k, v in actions.items()}
    actions = torch.cat(
        [actions["world_vector"], actions["rot_axangle"], actions["gripper"]], dim=1
    )

    chunk_actions = actions.reshape(-1, num_action_chunks, action_dim)

    return chunk_actions.numpy()


def prepare_actions_for_libero(
    raw_chunk_actions,
    model_backend,
) -> np.ndarray:
    chunk_actions = raw_chunk_actions
    if model_backend in ["openvla", "openvla_oft"]:
        chunk_actions[..., -1] = 2 * chunk_actions[..., -1] - 1
        chunk_actions[..., -1] = np.sign(chunk_actions[..., -1]) * -1.0
    return chunk_actions


def prepare_actions_for_calvin(
    raw_chunk_actions,
    model_backend,
) -> np.ndarray:
    chunk_actions = raw_chunk_actions
    if model_backend == "openpi":
        chunk_actions[..., -1] = np.sign(chunk_actions[..., -1])
    else:
        chunk_actions[..., -1] = np.where(chunk_actions[..., -1] > 0, 1, -1)
    return chunk_actions


def prepare_actions(
    raw_chunk_actions,
    env_type: str,
    model_backend: str,
    num_action_chunks,
    action_dim,
    action_scale: float = 1.0,
    policy: str = "widowx_bridge",
    maniskill_action_mode: str = "legacy",
) -> torch.Tensor | np.ndarray:
    raw_chunk_actions = (
        raw_chunk_actions.cpu().numpy()
        if isinstance(raw_chunk_actions, torch.Tensor)
        else raw_chunk_actions
    )

    if env_type == "libero":
        chunk_actions = prepare_actions_for_libero(
            raw_chunk_actions=raw_chunk_actions,
            model_backend=model_backend,
        )
    elif env_type == "maniskill":
        chunk_actions = prepare_actions_for_maniskill(
            raw_chunk_actions=raw_chunk_actions,
            num_action_chunks=num_action_chunks,
            action_dim=action_dim,
            action_scale=action_scale,
            policy=policy,
            action_mode=maniskill_action_mode,
        )
    elif env_type == "robotwin":
        chunk_actions = raw_chunk_actions
    elif env_type == "vlac_arx_singlearm":
        chunk_actions = raw_chunk_actions
    elif env_type == "calvin":
        chunk_actions = prepare_actions_for_calvin(
            raw_chunk_actions=raw_chunk_actions,
            model_backend=model_backend,
        )
    else:
        raise NotImplementedError

    return chunk_actions

"""Stable names and paths shared by rollout artifact producers."""

from pathlib import Path


def sanitize_robot_id(robot_id: str) -> str:
    return "".join(
        character if character.isalnum() or character in ("-", "_") else "_"
        for character in str(robot_id)
    )


def episode_stem(robot_id: str, episode_id: int) -> str:
    return f"{sanitize_robot_id(robot_id)}_episode_{int(episode_id):06d}"


def operator_label_output_dir(oopsie_output_dir: str) -> Path:
    """Keep recovery labels beside, but outside, an uploadable Oopsie session."""
    output = Path(oopsie_output_dir)
    directory_name = output.name or "oopsie_rollouts"
    return output.parent / f"{directory_name}_operator_labels"

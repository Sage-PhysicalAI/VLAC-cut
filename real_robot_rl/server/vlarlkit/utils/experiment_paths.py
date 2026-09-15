from pathlib import Path
from typing import Any


def _component(value: Any, name: str) -> str:
    component = str(value).strip()
    if not component or component in {".", ".."} or Path(component).name != component:
        raise ValueError(f"runner.{name} must be a single non-empty path component")
    return component


def resolve_reward_label_root(
    runner_cfg: Any,
    *,
    legacy_output_dir: str | Path | None = None,
    use_legacy_default: bool = False,
) -> Path | None:
    explicit = runner_cfg.get("reward_label_root", None)
    if explicit is not None:
        return Path(str(explicit)).resolve()

    experiment_root = runner_cfg.get("experiment_root", None)
    if experiment_root is not None:
        reward_name = runner_cfg.get("reward_name", None)
        if reward_name is None:
            raise ValueError(
                "runner.reward_name is required when runner.experiment_root is set"
            )
        return (
            Path(str(experiment_root)).resolve()
            / "methods"
            / _component(reward_name, "reward_name")
            / "rewards"
        )

    if use_legacy_default and legacy_output_dir is not None:
        return Path(legacy_output_dir).resolve() / "reward_labels"
    return None


def resolve_rollout_archive_dir(
    runner_cfg: Any,
    *,
    collection_only: bool,
    legacy_output_dir: str | Path | None = None,
    use_legacy_default: bool = False,
) -> Path | None:
    explicit = runner_cfg.get("rollout_archive_dir", None)
    if explicit is not None:
        return Path(str(explicit)).resolve()

    experiment_root = runner_cfg.get("experiment_root", None)
    if experiment_root is not None:
        root = Path(str(experiment_root)).resolve()
        if collection_only:
            dataset_name = _component(
                runner_cfg.get("dataset_name", "base"),
                "dataset_name",
            )
            return root / "datasets" / dataset_name

        reward_name = runner_cfg.get("reward_name", None)
        run_name = runner_cfg.get("run_name", None)
        if reward_name is None or run_name is None:
            raise ValueError(
                "runner.reward_name and runner.run_name are required for an online "
                "run when runner.experiment_root is set"
            )
        return (
            root
            / "methods"
            / _component(reward_name, "reward_name")
            / "runs"
            / _component(run_name, "run_name")
            / "rollouts"
        )

    if use_legacy_default and legacy_output_dir is not None:
        return Path(legacy_output_dir).resolve() / "rollout_dataset"
    return None

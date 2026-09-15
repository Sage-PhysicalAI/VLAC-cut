from vlarlkit.policies.dsrl import DSRLPolicy

__all__ = [
    "DSRLPolicy",
    "get_offpolicy_policy",
]


_OFFPOLICY_REGISTRY = {
    "dsrl": DSRLPolicy,
}


def get_offpolicy_policy(cfg, model, target_model, rank):
    """Route to the correct off-policy policy class based on config."""
    policy_class = cfg.algorithm.get("policy_class", "dsrl")
    cls = _OFFPOLICY_REGISTRY[policy_class]
    return cls(cfg, model, target_model, rank)

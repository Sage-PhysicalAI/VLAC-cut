import math
from typing import Any


def scale_flow_initial_noise(noise: Any, std: float) -> Any:
    std = float(std)
    if not math.isfinite(std) or std <= 0.0:
        raise ValueError(f"flow_initial_noise_std must be finite and > 0, got {std}")
    return noise * std

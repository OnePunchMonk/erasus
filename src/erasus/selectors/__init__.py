"""Coreset selectors and DiT sensitivity profiling."""

from erasus.core.config import SelectorConfig
from erasus.selectors.base import CoresetSelector, SelectorContext
from erasus.selectors.boundary_velocity import BoundaryVelocitySelector
from erasus.selectors.clip_diverse import ClipDiverseSelector
from erasus.selectors.random import RandomSelector
from erasus.selectors.sensitivity import SensitivityProfiler


def build_selector(config: SelectorConfig) -> CoresetSelector:
    """Construct one of the three explicit selector baselines without a registry."""
    if config.strategy == "random":
        return RandomSelector()
    if config.strategy == "clip_diverse":
        return ClipDiverseSelector()
    if config.strategy == "boundary_velocity":
        return BoundaryVelocitySelector()
    raise ValueError(f"Unknown selector strategy: {config.strategy}")


__all__ = [
    "BoundaryVelocitySelector",
    "ClipDiverseSelector",
    "CoresetSelector",
    "RandomSelector",
    "SelectorContext",
    "SensitivityProfiler",
    "build_selector",
]

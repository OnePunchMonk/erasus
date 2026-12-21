"""Flow-matching unlearning baselines and mergeable patch artifacts."""

from erasus.core.config import UnlearnerConfig
from erasus.unlearners.base import BaseUnlearner, PatchArtifact, UnlearnContext
from erasus.unlearners.closed_form import ClosedFormProjectionEdit
from erasus.unlearners.flow_esd import FlowESD
from erasus.unlearners.surgical_lora import SurgicalLoRA


def build_unlearner(config: UnlearnerConfig) -> BaseUnlearner:
    """Construct an unlearner explicitly, without decorator registration."""
    if config.strategy == "surgical_lora":
        return SurgicalLoRA()
    if config.strategy == "flow_esd":
        return FlowESD()
    if config.strategy == "closed_form":
        return ClosedFormProjectionEdit()
    raise ValueError(f"Unknown unlearner strategy: {config.strategy}")


__all__ = [
    "BaseUnlearner",
    "ClosedFormProjectionEdit",
    "FlowESD",
    "PatchArtifact",
    "SurgicalLoRA",
    "UnlearnContext",
    "build_unlearner",
]

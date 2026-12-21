"""Flow-DiT adapter protocol and scheduler-convention helpers.

The canonical convention in this package is ``x_0 = noise``, ``x_1 = clean`` and
``x_sigma = (1 - sigma) * x_1 + sigma * x_0``. Therefore ``dx/dsigma = x_0 - x_1``.
Adapters must implement the same convention through their wrapped scheduler.
"""

from __future__ import annotations

from collections import OrderedDict
from fnmatch import fnmatch
from typing import Dict, List, Optional, Protocol, Sequence, Tuple

import torch
from torch import nn

from erasus.core.types import PromptEncoding, TrajectorySample


def rectified_flow_state(x_0: torch.Tensor, x_1: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:
    """Interpolate noise ``x_0`` and clean data ``x_1`` at sigma in ``[0, 1]``."""
    if x_0.shape != x_1.shape:
        raise ValueError(f"x_0/x_1 shape mismatch: {x_0.shape} versus {x_1.shape}")
    sigma = sigma.to(device=x_0.device, dtype=x_0.dtype)
    while sigma.ndim < x_0.ndim:
        sigma = sigma.unsqueeze(-1)
    return (1.0 - sigma) * x_1 + sigma * x_0


def rectified_flow_target(x_0: torch.Tensor, x_1: torch.Tensor) -> torch.Tensor:
    """Return ``dx/dsigma = x_0 - x_1`` for the canonical flow path."""
    return x_0 - x_1


class FlowDiTAdapter(Protocol):
    """Minimal interface consumed by selectors, unlearners, and audit evaluators."""

    @property
    def transformer(self) -> nn.Module:
        """Expose the wrapped transformer for scoped optimization and audits."""
        ...

    def encode_prompts(self, prompts: Sequence[str]) -> PromptEncoding:
        """Encode prompts into CPU-cacheable embeddings."""
        ...

    def predict_velocity(
        self,
        x_t: torch.Tensor,
        sigmas: torch.Tensor,
        encoding: PromptEncoding,
        guidance_scale: float = 1.0,
    ) -> torch.Tensor:
        """Predict flow velocity with the same shape as ``x_t``."""
        ...

    def target_blocks(self) -> List[str]:
        """Return configurable transformer-block module names."""
        ...

    def get_submodule(self, name: str) -> nn.Module:
        """Resolve a dotted module name in the wrapped transformer."""
        ...

    def replace_transformer(self, module: nn.Module) -> None:
        """Restore or replace the wrapped transformer after a deployment transform."""
        ...

    def flow_state(self, sample: TrajectorySample, sigmas: torch.Tensor) -> torch.Tensor:
        """Construct a noised state using the wrapped scheduler's convention."""
        ...

    def velocity_target(self, sample: TrajectorySample) -> torch.Tensor:
        """Return the scheduler-consistent velocity target."""
        ...

    def initial_noise(self, prompt_id: str, seed: int) -> torch.Tensor:
        """Create deterministic model-ready initial noise for one prompt."""
        ...

    def generate_latents(
        self,
        encoding: PromptEncoding,
        initial_noise: torch.Tensor,
        num_inference_steps: int,
        guidance_scale: float,
    ) -> torch.Tensor:
        """Run the complete sampler from fixed initial noise and return final latents."""
        ...

    def decode_latents(self, latents: torch.Tensor) -> List[object]:
        """Decode real model latents to PIL images; toy adapters may return tensors."""
        ...

    def release_text_encoders(self) -> None:
        """Release text encoders after all required prompt embeddings are cached."""
        ...

    def scheduler_metadata(self) -> Dict[str, object]:
        """Describe the actual scheduler class, configuration, and sigma convention."""
        ...


def resolve_projections(
    adapter: FlowDiTAdapter,
    block_names: Sequence[str],
    projection_names: Optional[Sequence[str]] = None,
) -> "OrderedDict[str, nn.Linear]":
    """Resolve unique Linear projections inside selected blocks.

    Projection patterns match either the relative dotted name, a suffix, or a glob. No
    match is an error: silently falling back to every model weight would violate scoping.
    """
    resolved: "OrderedDict[str, nn.Linear]" = OrderedDict()
    available = set(adapter.target_blocks())
    for block_name in block_names:
        if block_name not in available:
            raise KeyError(f"Unknown target block {block_name!r}; available={sorted(available)}")
        block = adapter.get_submodule(block_name)
        for relative_name, module in block.named_modules():
            if not isinstance(module, nn.Linear):
                continue
            patterns = list(projection_names or [])
            matches = not patterns or any(
                fnmatch(relative_name, pattern)
                or relative_name == pattern
                or relative_name.endswith(f".{pattern}")
                for pattern in patterns
            )
            if matches:
                full_name = f"{block_name}.{relative_name}" if relative_name else block_name
                resolved[full_name] = module
    if not resolved:
        raise ValueError(
            f"No Linear projections matched blocks={list(block_names)} "
            f"patterns={list(projection_names or [])}"
        )
    return resolved


def batched_samples(
    samples: Dict[str, TrajectorySample], prompt_ids: Sequence[str]
) -> TrajectorySample:
    """Concatenate fixed trajectories along their batch dimension."""
    selected = [samples[prompt_id] for prompt_id in prompt_ids]
    if not selected:
        raise ValueError("At least one trajectory sample is required")
    first = selected[0]
    if any(sample.x_0.shape != first.x_0.shape for sample in selected):
        raise ValueError("All trajectories must have identical per-prompt shapes")
    return TrajectorySample(
        prompt_id=",".join(prompt_ids),
        x_0=torch.cat([sample.x_0 for sample in selected], dim=0),
        x_1=torch.cat([sample.x_1 for sample in selected], dim=0),
    )


def validate_pair(before: torch.Tensor, after: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Validate a before/after tensor pair and return it unchanged."""
    if before.shape != after.shape:
        raise ValueError(f"Before/after shape mismatch: {before.shape} versus {after.shape}")
    return before, after

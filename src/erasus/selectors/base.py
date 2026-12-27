"""Common coreset-selector interface and embedding helpers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Mapping, Protocol, Sequence

import torch
import torch.nn.functional as F

from erasus.core.types import (
    CoresetSelection,
    PromptEncoding,
    PromptItem,
    TrajectorySample,
    encoding_for,
)
from erasus.models.base import FlowDiTAdapter, batched_samples


@dataclass
class SelectorContext:
    """Constants shared by every selector in a single-variable ablation."""

    adapter: FlowDiTAdapter
    samples: Mapping[str, TrajectorySample]
    encodings: Mapping[str, PromptEncoding]
    anchor_encoding: PromptEncoding
    forget_ids: Sequence[str]
    timesteps: Sequence[float]
    seed: int


class CoresetSelector(Protocol):
    """Select a fixed-budget retain coreset from candidate prompts."""

    def select(
        self,
        candidates: Sequence[PromptItem],
        k: int,
        context: SelectorContext,
        diversity_lambda: float = 0.0,
    ) -> CoresetSelection:
        """Return candidate-relative indices and stable prompt IDs."""
        ...


def validate_budget(candidates: Sequence[PromptItem], k: int) -> int:
    """Validate a non-empty candidate pool and return a bounded selection budget."""
    if not candidates:
        raise ValueError("Cannot select from an empty candidate pool")
    if k <= 0:
        raise ValueError("Coreset budget k must be positive")
    return min(k, len(candidates))


def candidate_embeddings(
    candidates: Sequence[PromptItem], context: SelectorContext
) -> torch.Tensor:
    """Return L2-normalized ``[N, D]`` CPU embeddings for diversity calculations."""
    encoding = encoding_for(context.encodings, [item.id for item in candidates])
    embeddings = encoding.embeddings.detach().cpu().float()
    if embeddings.ndim == 3:
        embeddings = embeddings.mean(dim=1)
    if embeddings.ndim != 2 or embeddings.shape[0] != len(candidates):
        raise ValueError(f"Expected [N, D] prompt embeddings, got {embeddings.shape}")
    return F.normalize(embeddings, dim=-1)


def joined_forget_batch(context: SelectorContext) -> tuple:
    """Join fixed forget trajectories and encodings without changing their values."""
    sample_map: Dict[str, TrajectorySample] = dict(context.samples)
    sample = batched_samples(sample_map, list(context.forget_ids))
    encoding = encoding_for(context.encodings, list(context.forget_ids))
    return sample, encoding


def normalized_flat_velocity(velocity: torch.Tensor) -> torch.Tensor:
    """Flatten each batch item and L2-normalize its complete velocity field."""
    return F.normalize(velocity.reshape(velocity.shape[0], -1).float(), dim=-1)


def embedding_from_single(encoding: PromptEncoding) -> torch.Tensor:
    """Convert one prompt encoding to a normalized CPU vector."""
    embeddings = encoding.embeddings.detach().cpu().float()
    if embeddings.ndim == 3:
        embeddings = embeddings.mean(dim=1)
    return F.normalize(embeddings.reshape(1, -1), dim=-1)


def selected_payload(
    candidates: Sequence[PromptItem], indices: Sequence[int], scores: Sequence[float]
) -> tuple[List[int], List[str], List[float]]:
    """Build aligned index, prompt-ID, and score lists."""
    return (
        list(indices),
        [candidates[index].id for index in indices],
        [float(score) for score in scores],
    )

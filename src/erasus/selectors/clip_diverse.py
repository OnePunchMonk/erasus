"""Embedding-space k-center/farthest-point diversity baseline."""

from __future__ import annotations

import random
from typing import Sequence

import torch

from erasus.core.types import CoresetSelection, PromptItem
from erasus.selectors.base import (
    SelectorContext,
    candidate_embeddings,
    selected_payload,
    validate_budget,
)


class ClipDiverseSelector:
    """Greedy k-center selection over cached text embeddings.

    The name reflects the usual CLIP text-embedding use case, but any cached prompt
    embedding with the same shape can be used; no CLIP model is downloaded here.
    """

    def select(
        self,
        candidates: Sequence[PromptItem],
        k: int,
        context: SelectorContext,
        diversity_lambda: float = 0.0,
    ) -> CoresetSelection:
        """Maximize distance to the nearest already-selected embedding."""
        budget = validate_budget(candidates, k)
        embeddings = candidate_embeddings(candidates, context)
        distances = (1.0 - embeddings @ embeddings.transpose(0, 1)).clamp_min(0.0)
        first = random.Random(context.seed).randrange(len(candidates))
        indices = [first]
        nearest = distances[first].clone()
        scores = [0.0]
        while len(indices) < budget:
            nearest[indices] = -1.0
            next_index = int(torch.argmax(nearest).item())
            scores.append(float(nearest[next_index].item()))
            indices.append(next_index)
            nearest = torch.minimum(nearest, distances[next_index])
        index_list, prompt_ids, score_list = selected_payload(candidates, indices, scores)
        return CoresetSelection(
            indices=index_list,
            prompt_ids=prompt_ids,
            scores=score_list,
            metadata={
                "strategy": "clip_diverse",
                "seed": context.seed,
                "initial_index": first,
                "metric": "cosine_distance_k_center",
            },
        )

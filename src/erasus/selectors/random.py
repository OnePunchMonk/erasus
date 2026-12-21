"""Uniform random retain-coreset baseline."""

from __future__ import annotations

import random
from typing import Sequence

from erasus.core.types import CoresetSelection, PromptItem
from erasus.selectors.base import SelectorContext, selected_payload, validate_budget


class RandomSelector:
    """Select uniformly without replacement using a run-local deterministic RNG."""

    def select(
        self,
        candidates: Sequence[PromptItem],
        k: int,
        context: SelectorContext,
        diversity_lambda: float = 0.0,
    ) -> CoresetSelection:
        """Select ``k`` unique candidate positions."""
        budget = validate_budget(candidates, k)
        indices = random.Random(context.seed).sample(range(len(candidates)), budget)
        index_list, prompt_ids, scores = selected_payload(candidates, indices, [1.0] * budget)
        return CoresetSelection(
            indices=index_list,
            prompt_ids=prompt_ids,
            scores=scores,
            metadata={"strategy": "random", "seed": context.seed},
        )

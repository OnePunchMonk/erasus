"""Determinism, budget, and actual velocity-space selector tests."""

from __future__ import annotations

import pytest
import torch

from erasus.core.types import encoding_for
from erasus.models.base import batched_samples
from erasus.selectors import (
    BoundaryVelocitySelector,
    ClipDiverseSelector,
    RandomSelector,
    SelectorContext,
)
from erasus.selectors.base import normalized_flat_velocity


def _context(prepared) -> SelectorContext:
    return SelectorContext(
        adapter=prepared.adapter,
        samples=prepared.samples,
        encodings=prepared.encodings,
        forget_ids=[item.id for item in prepared.pool.forget],
        timesteps=[0.5],
        seed=42,
    )


def test_random_selector_is_deterministic(prepared) -> None:
    candidates = prepared.pool.hard_neighbour_retain
    context = _context(prepared)
    first = RandomSelector().select(candidates, 2, context)
    second = RandomSelector().select(candidates, 2, context)
    assert first.to_dict() == second.to_dict()
    assert len(set(first.indices)) == 2
    assert len(first.prompt_ids) == 2


def test_clip_diverse_is_deterministic_and_unique(prepared) -> None:
    candidates = prepared.pool.hard_neighbour_retain
    context = _context(prepared)
    first = ClipDiverseSelector().select(candidates, 3, context)
    second = ClipDiverseSelector().select(candidates, 3, context)
    assert first.to_dict() == second.to_dict()
    assert len(set(first.indices)) == 3
    assert first.metadata["metric"] == "cosine_distance_k_center"


def test_boundary_velocity_matches_independent_cosine_calculation(prepared) -> None:
    candidates = prepared.pool.hard_neighbour_retain
    context = _context(prepared)
    selection = BoundaryVelocitySelector().select(candidates, 2, context, diversity_lambda=0.75)
    assert len(set(selection.indices)) == 2
    assert selection.metadata["diversity_lambda"] == 0.75
    assert selection.metadata["timesteps"] == [0.5]

    forget_ids = list(context.forget_ids)
    forget_sample = batched_samples(dict(prepared.samples), forget_ids)
    forget_encoding = encoding_for(prepared.encodings, forget_ids)
    sigma = torch.tensor([0.5])
    state = prepared.adapter.flow_state(forget_sample, sigma)
    with torch.no_grad():
        forget_velocity = prepared.adapter.predict_velocity(state, sigma, forget_encoding)
        reference = torch.nn.functional.normalize(
            normalized_flat_velocity(forget_velocity).mean(dim=0, keepdim=True), dim=-1
        )
        candidate = candidates[0]
        candidate_sample = prepared.samples[candidate.id]
        candidate_state = prepared.adapter.flow_state(candidate_sample, sigma)
        candidate_velocity = prepared.adapter.predict_velocity(
            candidate_state, sigma, prepared.encodings[candidate.id]
        )
        field = normalized_flat_velocity(candidate_velocity)
        expected = float((1.0 - (field @ reference.transpose(0, 1)).squeeze(1)).mean())
    actual = selection.metadata["boundary_distances"][candidate.id]
    assert actual == pytest.approx(expected, abs=1e-6)
    assert selection.metadata["per_timestep"][candidate.id] == pytest.approx([expected])


def test_selector_rejects_empty_pool_and_nonpositive_budget(prepared) -> None:
    context = _context(prepared)
    with pytest.raises(ValueError, match="empty"):
        RandomSelector().select([], 1, context)
    with pytest.raises(ValueError, match="positive"):
        RandomSelector().select(prepared.pool.hard_neighbour_retain, 0, context)

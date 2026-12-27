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
from erasus.selectors.sensitivity import _repeat_encoding


def _context(prepared) -> SelectorContext:
    return SelectorContext(
        adapter=prepared.adapter,
        samples=prepared.samples,
        encodings=prepared.encodings,
        anchor_encoding=prepared.anchor_encoding,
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
    batch_size = forget_sample.x_0.shape[0]
    anchor_encoding = prepared.anchor_encoding
    if anchor_encoding.embeddings.shape[0] == 1 and batch_size > 1:
        anchor_encoding = _repeat_encoding(anchor_encoding, batch_size)
    sigma = torch.full((batch_size,), 0.5, dtype=torch.float32)
    state = prepared.adapter.flow_state(forget_sample, sigma)
    with torch.no_grad():
        anchor_velocity = prepared.adapter.predict_velocity(state, sigma, anchor_encoding)
        forget_velocity = prepared.adapter.predict_velocity(state, sigma, forget_encoding)
        forget_residuals = normalized_flat_velocity(forget_velocity - anchor_velocity)
        candidate = candidates[0]
        encoding = prepared.encodings[candidate.id]
        if encoding.embeddings.shape[0] == 1 and batch_size > 1:
            encoding = _repeat_encoding(encoding, batch_size)
        candidate_velocity = prepared.adapter.predict_velocity(state, sigma, encoding)
        candidate_residual = normalized_flat_velocity(candidate_velocity - anchor_velocity)
        expected = float((1.0 - (candidate_residual * forget_residuals).sum(dim=1)).mean())
    actual = selection.metadata["boundary_distances"][candidate.id]
    assert actual == pytest.approx(expected, abs=1e-6)
    assert selection.metadata["per_timestep"][candidate.id] == pytest.approx([expected])


def test_selector_rejects_empty_pool_and_nonpositive_budget(prepared) -> None:
    context = _context(prepared)
    with pytest.raises(ValueError, match="empty"):
        RandomSelector().select([], 1, context)
    with pytest.raises(ValueError, match="positive"):
        RandomSelector().select(prepared.pool.hard_neighbour_retain, 0, context)

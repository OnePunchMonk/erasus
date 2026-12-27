"""Boundary-aware retain coreset selection in model velocity-field space."""

from __future__ import annotations

from typing import Dict, List, Sequence

import torch

from erasus.core.types import CoresetSelection, PromptItem, encoding_for
from erasus.models.base import batched_samples
from erasus.selectors.base import (
    SelectorContext,
    candidate_embeddings,
    normalized_flat_velocity,
    selected_payload,
    validate_budget,
)
from erasus.selectors.sensitivity import _repeat_encoding


class BoundaryVelocitySelector:
    """Select close forget/retain velocity neighbours with explicit diversity.

    For every sigma, the forget samples' flow states are shared probe states: each
    prompt is evaluated on the *same* noisy states through its conditional residual
    ``v(x, sigma, prompt) - v(x, sigma, anchor)``, so candidates and forget prompts are
    never compared across different noisy inputs. A candidate's boundary distance is
    its mean per-probe cosine distance from the forget residuals, averaged over sigmas.
    Greedy selection minimizes ``boundary_distance - lambda * nearest_selected_embedding_distance``
    so a large lambda covers the boundary instead of collapsing onto duplicate prompts.
    """

    def select(
        self,
        candidates: Sequence[PromptItem],
        k: int,
        context: SelectorContext,
        diversity_lambda: float = 0.0,
    ) -> CoresetSelection:
        """Compute actual model velocities and select a boundary-aware retain coreset."""
        budget = validate_budget(candidates, k)
        if diversity_lambda < 0:
            raise ValueError("diversity_lambda must be non-negative")
        boundary, per_timestep = self._boundary_distances(candidates, context)
        embeddings = candidate_embeddings(candidates, context)
        embedding_distances = (1.0 - embeddings @ embeddings.transpose(0, 1)).clamp_min(0.0)

        first = int(torch.argmin(boundary).item())
        indices = [first]
        objective_scores = [float(boundary[first].item())]
        nearest_diversity = embedding_distances[first].clone()
        while len(indices) < budget:
            objective = boundary - diversity_lambda * nearest_diversity
            objective[indices] = float("inf")
            next_index = int(torch.argmin(objective).item())
            indices.append(next_index)
            objective_scores.append(float(objective[next_index].item()))
            nearest_diversity = torch.minimum(nearest_diversity, embedding_distances[next_index])

        index_list, prompt_ids, scores = selected_payload(candidates, indices, objective_scores)
        return CoresetSelection(
            indices=index_list,
            prompt_ids=prompt_ids,
            scores=scores,
            metadata={
                "strategy": "boundary_velocity",
                "metric": "mean_cosine_distance_between_conditional_residuals",
                "diversity_lambda": float(diversity_lambda),
                "timesteps": [float(sigma) for sigma in context.timesteps],
                "boundary_distances": {
                    item.id: float(boundary[index].item()) for index, item in enumerate(candidates)
                },
                "per_timestep": per_timestep,
                "selection_objective": "boundary_distance-lambda*embedding_diversity",
            },
        )

    def _boundary_distances(
        self, candidates: Sequence[PromptItem], context: SelectorContext
    ) -> tuple[torch.Tensor, Dict[str, List[float]]]:
        """Return mean and per-sigma candidate distances from forget residual references.

        Every prompt is scored on the shared probe states (the forget samples' flow
        states at each sigma) via conditional residuals ``v(x, sigma, c) - v(x, sigma,
        anchor)``; the per-probe cosine distances are averaged over probes and sigmas.
        """
        if not context.timesteps:
            raise ValueError("Boundary velocity selection requires at least one sigma")
        forget_ids = list(context.forget_ids)
        forget_sample = batched_samples(dict(context.samples), forget_ids)
        forget_encoding = encoding_for(context.encodings, forget_ids)
        batch_size = forget_sample.x_0.shape[0]
        anchor_encoding = context.anchor_encoding
        if anchor_encoding.embeddings.shape[0] not in {1, batch_size}:
            raise ValueError("Anchor encoding batch must be one or match the forget batch")
        if anchor_encoding.embeddings.shape[0] == 1 and batch_size > 1:
            anchor_encoding = _repeat_encoding(anchor_encoding, batch_size)
        candidate_distances: List[torch.Tensor] = []
        per_timestep: Dict[str, List[float]] = {item.id: [] for item in candidates}

        with torch.no_grad():
            for sigma_value in context.timesteps:
                sigma = torch.full((batch_size,), float(sigma_value), dtype=torch.float32)
                probe_state = context.adapter.flow_state(forget_sample, sigma)
                sigma = sigma.to(probe_state.device)
                anchor_velocity = context.adapter.predict_velocity(
                    probe_state, sigma, anchor_encoding
                )
                forget_velocity = context.adapter.predict_velocity(
                    probe_state, sigma, forget_encoding
                )
                forget_residuals = normalized_flat_velocity(forget_velocity - anchor_velocity)

                sigma_distances: List[torch.Tensor] = []
                for item in candidates:
                    encoding = context.encodings[item.id]
                    if encoding.embeddings.shape[0] == 1 and batch_size > 1:
                        encoding = _repeat_encoding(encoding, batch_size)
                    velocity = context.adapter.predict_velocity(probe_state, sigma, encoding)
                    residual = normalized_flat_velocity(velocity - anchor_velocity)
                    distance = (1.0 - (residual * forget_residuals).sum(dim=1)).mean()
                    sigma_distances.append(distance.detach().cpu())
                    per_timestep[item.id].append(float(distance.item()))
                candidate_distances.append(torch.stack(sigma_distances))

        return torch.stack(candidate_distances).mean(dim=0), per_timestep

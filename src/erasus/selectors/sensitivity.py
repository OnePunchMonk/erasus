"""Gradient-based DiT-block and sigma-window sensitivity profiling."""

from __future__ import annotations

from typing import Dict, List, Mapping, Sequence, Tuple

import torch
import torch.nn.functional as F

from erasus.core.config import SensitivityConfig
from erasus.core.types import PromptEncoding, SensitivityProfile, TrajectorySample, encoding_for
from erasus.models.base import FlowDiTAdapter, batched_samples


class SensitivityProfiler:
    """Measure forget-suppression gradient influence for each block and sigma.

    The profiled loss is ``MSE(v_forget, v_anchor.detach())``. For each block we take
    gradients with respect to only that block's parameters, sum their squared L2 norms,
    and retain the graph for the remaining blocks. This is influence profiling, not a
    claim that gradient magnitude alone proves semantic causality.
    """

    def profile(
        self,
        adapter: FlowDiTAdapter,
        samples: Mapping[str, TrajectorySample],
        encodings: Mapping[str, PromptEncoding],
        forget_ids: Sequence[str],
        anchor_encoding: PromptEncoding,
        config: SensitivityConfig,
    ) -> SensitivityProfile:
        """Return per-block/per-sigma scores and the selected top-k scope."""
        blocks = adapter.target_blocks()
        if not blocks:
            raise ValueError("The adapter exposed no target transformer blocks")
        if config.top_k_blocks > len(blocks):
            raise ValueError("top_k_blocks exceeds the number of available blocks")
        sample = batched_samples(dict(samples), list(forget_ids))
        encoding = encoding_for(encodings, list(forget_ids))
        batch_size = sample.x_0.shape[0]
        if anchor_encoding.embeddings.shape[0] not in {1, batch_size}:
            raise ValueError("Anchor encoding batch must be one or match the forget batch")
        if anchor_encoding.embeddings.shape[0] == 1 and batch_size > 1:
            anchor_encoding = _repeat_encoding(anchor_encoding, batch_size)

        block_scores = {block: 0.0 for block in blocks}
        timestep_scores: Dict[str, float] = {}
        detailed: Dict[str, Dict[str, float]] = {block: {} for block in blocks}
        for sigma_value in config.timesteps:
            sigma = torch.full((batch_size,), float(sigma_value), dtype=torch.float32)
            state = adapter.flow_state(sample, sigma)
            sigma = sigma.to(state.device)
            forget_velocity = adapter.predict_velocity(state, sigma, encoding)
            with torch.no_grad():
                anchor_velocity = adapter.predict_velocity(state, sigma, anchor_encoding)
            loss = F.mse_loss(forget_velocity.float(), anchor_velocity.float())
            sigma_total = 0.0
            for block_name in blocks:
                block = adapter.get_submodule(block_name)
                parameters = [
                    parameter for parameter in block.parameters() if parameter.requires_grad
                ]
                if not parameters:
                    raise ValueError(f"Block {block_name} has no trainable parameters")
                gradients = torch.autograd.grad(
                    loss,
                    parameters,
                    retain_graph=True,
                    allow_unused=True,
                )
                score = sum(
                    float(gradient.detach().float().pow(2).sum().item())
                    for gradient in gradients
                    if gradient is not None
                )
                block_scores[block_name] += score
                detailed[block_name][str(float(sigma_value))] = score
                sigma_total += score
            timestep_scores[str(float(sigma_value))] = sigma_total

        selected_blocks = sorted(blocks, key=lambda name: (-block_scores[name], name))[
            : config.top_k_blocks
        ]
        window, window_scores = self._select_window(config, timestep_scores)
        return SensitivityProfile(
            block_scores=block_scores,
            timestep_scores=timestep_scores,
            selected_blocks=selected_blocks,
            timestep_window=window,
            metadata={
                "loss": "mse(forget_velocity, detached_anchor_velocity)",
                "per_block_per_timestep": detailed,
                "window_scores": window_scores,
                "anchor_prompt_batch": batch_size,
            },
        )

    @staticmethod
    def _select_window(
        config: SensitivityConfig, timestep_scores: Mapping[str, float]
    ) -> Tuple[Tuple[float, float], Dict[str, float]]:
        """Select the configured window with the largest mean profiled influence."""
        scores: Dict[str, float] = {}
        windows: List[Tuple[Tuple[float, float], float]] = []
        for raw_window in config.windows:
            window = (float(raw_window[0]), float(raw_window[1]))
            values = [
                score
                for sigma, score in ((float(key), value) for key, value in timestep_scores.items())
                if window[0] <= sigma < window[1] or (window[1] == 1.0 and sigma == 1.0)
            ]
            if values:
                mean_score = sum(values) / len(values)
                scores[str(list(window))] = mean_score
                windows.append((window, mean_score))
        if not windows:
            raise ValueError("No configured sensitivity window contains a profiled sigma")
        selected = max(windows, key=lambda item: (item[1], -item[0][0], -item[0][1]))[0]
        return selected, scores


def _repeat_encoding(encoding: PromptEncoding, batch_size: int) -> PromptEncoding:
    """Repeat every populated prompt tensor along its batch dimension."""

    def repeat(tensor: torch.Tensor | None) -> torch.Tensor | None:
        if tensor is None:
            return None
        return tensor.repeat(batch_size, *([1] * (tensor.ndim - 1)))

    return PromptEncoding(
        embeddings=repeat(encoding.embeddings),
        pooled=repeat(encoding.pooled),
        negative_embeddings=repeat(encoding.negative_embeddings),
        negative_pooled=repeat(encoding.negative_pooled),
    )

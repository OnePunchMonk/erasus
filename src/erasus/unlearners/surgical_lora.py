"""Block- and sigma-scoped low-rank flow-concept suppression."""

from __future__ import annotations

from typing import Dict, List, Tuple

import torch
from torch import nn

from erasus.models.base import FlowDiTAdapter
from erasus.unlearners.base import (
    PatchArtifact,
    UnlearnContext,
    _low_rank_hook,
    collate_examples,
    frozen_transformer,
    make_training_examples,
    projections_for,
    velocity_loss,
)


class SurgicalLoRA:
    """Train mergeable LoRA factors with boundary-retain velocity regularization."""

    def unlearn(self, adapter: FlowDiTAdapter, context: UnlearnContext) -> PatchArtifact:
        """Train only scoped factors, remove hooks, and return an unapplied artifact."""
        projections = projections_for(adapter, context)
        forget_examples = make_training_examples(
            adapter, context, list(context.forget_ids), retain=False
        )
        retain_examples = make_training_examples(
            adapter, context, list(context.retain_ids), retain=True
        )
        config = context.config
        factors: Dict[str, Tuple[nn.Parameter, nn.Parameter]] = {}
        handles: Dict[str, object] = {}
        history: List[Dict[str, float]] = []
        scaling = 1.0

        with frozen_transformer(adapter):
            try:
                for name, module in projections.items():
                    weight = module.weight
                    a = nn.Parameter(
                        torch.randn(
                            config.rank,
                            module.in_features,
                            device=weight.device,
                            dtype=torch.float32,
                        )
                        / (module.in_features**0.5)
                    )
                    b = nn.Parameter(
                        torch.zeros(
                            module.out_features,
                            config.rank,
                            device=weight.device,
                            dtype=torch.float32,
                        )
                    )
                    factors[name] = (a, b)
                    handles[name] = module.register_forward_hook(_low_rank_hook(a, b, scaling))

                optimizer = torch.optim.Adam(
                    [parameter for pair in factors.values() for parameter in pair],
                    lr=config.learning_rate,
                )
                for step in range(config.steps):
                    optimizer.zero_grad(set_to_none=True)
                    forget_batch = collate_examples(
                        forget_examples,
                        context.encodings,
                        step,
                        config.batch_size,
                    )
                    forget_loss = velocity_loss(adapter, forget_batch)
                    if retain_examples:
                        retain_batch = collate_examples(
                            retain_examples,
                            context.encodings,
                            step,
                            config.batch_size,
                        )
                        retain_loss = velocity_loss(adapter, retain_batch)
                    else:
                        retain_loss = forget_loss * 0.0
                    total_loss = forget_loss + config.retain_weight * retain_loss
                    total_loss.backward()
                    optimizer.step()
                    history.append(
                        {
                            "step": float(step),
                            "forget_loss": float(forget_loss.detach().cpu()),
                            "retain_loss": float(retain_loss.detach().cpu()),
                            "total_loss": float(total_loss.detach().cpu()),
                        }
                    )
            finally:
                for handle in handles.values():
                    handle.remove()

        tensors: Dict[str, torch.Tensor] = {}
        for name, (a, b) in factors.items():
            tensors[f"{name}::lora_a"] = a.detach().cpu()
            tensors[f"{name}::lora_b"] = b.detach().cpu()
        return PatchArtifact(
            kind="low_rank",
            tensors=tensors,
            target_modules=list(projections),
            blocks=list(context.target_blocks),
            timestep_window=context.timestep_window,
            rank=config.rank,
            scaling=scaling,
            metadata={
                "strategy": "surgical_lora",
                "steps": config.steps,
                "learning_rate": config.learning_rate,
                "retain_weight": config.retain_weight,
                "negative_guidance": config.negative_guidance,
                "retain_prompt_ids": list(context.retain_ids),
                "sigmas": [float(sigma) for sigma in context.sigmas],
                "history": history,
            },
        )

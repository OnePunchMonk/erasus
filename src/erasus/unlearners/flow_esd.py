"""Flow-matching negative-guidance/velocity-suppression baseline."""

from __future__ import annotations

from typing import Dict, List

import torch

from erasus.models.base import FlowDiTAdapter
from erasus.unlearners.base import (
    PatchArtifact,
    UnlearnContext,
    collate_examples,
    frozen_transformer,
    make_training_examples,
    projections_for,
    velocity_loss,
)


class FlowESD:
    """Fine-tune selected projections toward detached negative-guidance targets.

    This is a flow-velocity objective, not the legacy UNet epsilon-prediction ESD loss.
    The resulting dense deltas are restored out of the model and returned as a patch.
    """

    def unlearn(self, adapter: FlowDiTAdapter, context: UnlearnContext) -> PatchArtifact:
        """Optimize scoped dense weights and return their restored dense delta."""
        projections = projections_for(adapter, context)
        forget_examples = make_training_examples(
            adapter, context, list(context.forget_ids), retain=False
        )
        retain_examples = make_training_examples(
            adapter, context, list(context.retain_ids), retain=True
        )
        originals = {
            name: module.weight.detach().cpu().clone() for name, module in projections.items()
        }
        config = context.config
        history: List[Dict[str, float]] = []
        deltas: Dict[str, torch.Tensor] = {}

        with frozen_transformer(adapter):
            try:
                for module in projections.values():
                    module.weight.requires_grad_(True)
                optimizer = torch.optim.Adam(
                    [module.weight for module in projections.values()],
                    lr=config.learning_rate,
                )
                for step in range(config.steps):
                    optimizer.zero_grad(set_to_none=True)
                    forget_loss = velocity_loss(
                        adapter,
                        collate_examples(
                            forget_examples, context.encodings, step, config.batch_size
                        ),
                    )
                    if retain_examples:
                        retain_loss = velocity_loss(
                            adapter,
                            collate_examples(
                                retain_examples, context.encodings, step, config.batch_size
                            ),
                        )
                    else:
                        retain_loss = forget_loss * 0.0
                    total = forget_loss + config.retain_weight * retain_loss
                    total.backward()
                    optimizer.step()
                    history.append(
                        {
                            "step": float(step),
                            "forget_loss": float(forget_loss.detach().cpu()),
                            "retain_loss": float(retain_loss.detach().cpu()),
                            "total_loss": float(total.detach().cpu()),
                        }
                    )
                deltas = {
                    name: (module.weight.detach().cpu() - originals[name])
                    for name, module in projections.items()
                }
            finally:
                with torch.no_grad():
                    for name, module in projections.items():
                        module.weight.copy_(originals[name])

        return PatchArtifact(
            kind="dense",
            tensors={f"{name}::weight": delta for name, delta in deltas.items()},
            target_modules=list(projections),
            blocks=list(context.target_blocks),
            timestep_window=context.timestep_window,
            metadata={
                "strategy": "flow_esd",
                "steps": config.steps,
                "learning_rate": config.learning_rate,
                "retain_weight": config.retain_weight,
                "negative_guidance": config.negative_guidance,
                "retain_prompt_ids": list(context.retain_ids),
                "sigmas": [float(sigma) for sigma in context.sigmas],
                "history": history,
            },
        )

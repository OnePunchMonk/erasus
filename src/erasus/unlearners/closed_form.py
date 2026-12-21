"""Optional regularized linear-projection edit for flow-matching DiTs."""

from __future__ import annotations

from typing import Dict, List, Tuple

import torch
from torch import nn

from erasus.core.types import PromptEncoding
from erasus.models.base import FlowDiTAdapter
from erasus.unlearners.base import (
    PatchArtifact,
    TrainingExample,
    UnlearnContext,
    make_training_examples,
    projections_for,
)


class ClosedFormProjectionEdit:
    """Fit a ridge-regularized dense edit from captured Linear activations.

    For each selected projection we solve
    ``Delta = R^T X (X^T X + ridge I)^-1`` where ``X`` contains flattened inputs and
    ``R`` is the desired output residual. Forget residuals come from paired conditional
    and anchor outputs; retain residuals are zero. No iterative fallback is used.
    """

    def unlearn(self, adapter: FlowDiTAdapter, context: UnlearnContext) -> PatchArtifact:
        """Capture paired activations, solve each projection, and return a dense patch."""
        projections = projections_for(adapter, context)
        forget_examples = make_training_examples(
            adapter, context, list(context.forget_ids), retain=False
        )
        retain_examples = make_training_examples(
            adapter, context, list(context.retain_ids), retain=True
        )
        inputs: Dict[str, List[torch.Tensor]] = {name: [] for name in projections}
        residuals: Dict[str, List[torch.Tensor]] = {name: [] for name in projections}
        guidance = context.config.negative_guidance

        for example in forget_examples:
            conditional = self._capture(
                adapter,
                projections,
                example,
                context.encodings[example.prompt_id],
            )
            anchor = self._capture(adapter, projections, example, context.anchor_encoding)
            for name in projections:
                x_value, conditional_output = conditional[name]
                anchor_input, anchor_output = anchor[name]
                if x_value.shape != anchor_input.shape:
                    raise ValueError(f"Conditional/anchor input mismatch at {name}")
                residual = (1.0 + guidance) * (anchor_output - conditional_output)
                inputs[name].append(x_value)
                residuals[name].append(residual)

        for example in retain_examples:
            captured = self._capture(
                adapter,
                projections,
                example,
                context.encodings[example.prompt_id],
            )
            for name, (x_value, output) in captured.items():
                inputs[name].append(x_value)
                residuals[name].append(torch.zeros_like(output))

        ridge = context.config.closed_form_ridge
        if ridge <= 0:
            raise ValueError("closed_form_ridge must be positive")
        deltas: Dict[str, torch.Tensor] = {}
        for name, module in projections.items():
            if not inputs[name]:
                raise ValueError(f"No activations captured for {name}")
            x_matrix = torch.cat(inputs[name], dim=0).double()
            residual_matrix = torch.cat(residuals[name], dim=0).double()
            if x_matrix.shape[1] != module.in_features:
                raise ValueError(f"Activation width mismatch at {name}")
            gram = x_matrix.transpose(0, 1) @ x_matrix
            cross = x_matrix.transpose(0, 1) @ residual_matrix
            regularizer = ridge * torch.eye(gram.shape[0], dtype=gram.dtype)
            solution = torch.linalg.solve(gram + regularizer, cross)
            deltas[name] = solution.transpose(0, 1).to(dtype=module.weight.dtype).cpu()

        return PatchArtifact(
            kind="dense",
            tensors={f"{name}::weight": delta for name, delta in deltas.items()},
            target_modules=list(projections),
            blocks=list(context.target_blocks),
            timestep_window=context.timestep_window,
            metadata={
                "strategy": "closed_form",
                "ridge": ridge,
                "negative_guidance": guidance,
                "retain_prompt_ids": list(context.retain_ids),
                "sigmas": [float(sigma) for sigma in context.sigmas],
                "solution": "ridge_regression_on_paired_linear_activations",
            },
        )

    @staticmethod
    def _capture(
        adapter: FlowDiTAdapter,
        projections: Dict[str, nn.Linear],
        example: TrainingExample,
        encoding: PromptEncoding,
    ) -> Dict[str, Tuple[torch.Tensor, torch.Tensor]]:
        """Capture flattened Linear inputs/outputs for one fixed trajectory state."""
        captured: Dict[str, List[torch.Tensor]] = {name: [] for name in projections}
        handles: List[object] = []

        def make_hook(name: str) -> object:
            def hook(
                module: nn.Module,
                args: Tuple[torch.Tensor, ...],
                output: torch.Tensor,
            ) -> None:
                del module
                captured[name] = [
                    args[0].detach().reshape(-1, args[0].shape[-1]).cpu(),
                    output.detach().reshape(-1, output.shape[-1]).cpu(),
                ]

            return hook

        try:
            for name, module in projections.items():
                handles.append(module.register_forward_hook(make_hook(name)))
            with torch.no_grad():
                sigma = torch.tensor([example.sigma], dtype=torch.float32)
                adapter.predict_velocity(example.state, sigma, encoding)
        finally:
            for handle in handles:
                handle.remove()
        missing = [name for name, value in captured.items() if not value]
        if missing:
            raise RuntimeError(f"Projections were not executed during capture: {missing}")
        return {name: (value[0], value[1]) for name, value in captured.items()}

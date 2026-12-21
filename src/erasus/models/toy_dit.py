"""Tiny two-block flow-matching DiT for fast, real CPU pipeline tests."""

from __future__ import annotations

import hashlib
import re
from typing import Dict, List, Sequence

import torch
import torch.nn.functional as F
from torch import nn

from erasus.core.config import ModelConfig
from erasus.core.seed import fixed_noise, resolve_device, resolve_dtype, sigma_batch
from erasus.core.types import PromptEncoding, TrajectorySample
from erasus.models.base import rectified_flow_state, rectified_flow_target

_SYNONYMS = {
    "crimson": "red",
    "scarlet": "red",
    "block": "cube",
    "box": "cube",
    "ball": "sphere",
    "azure": "blue",
    "picture": "photo",
    "image": "photo",
}


def _toy_token_embedding(text: str, dimension: int) -> torch.Tensor:
    """Embed canonicalized tokens deterministically without a downloaded text encoder."""
    tokens = re.findall(r"[a-z0-9]+", text.lower())
    vector = torch.zeros(dimension, dtype=torch.float32)
    for token in tokens:
        token = _SYNONYMS.get(token, token)
        digest = hashlib.sha256(token.encode("utf-8")).digest()
        index = int.from_bytes(digest[:4], "big") % dimension
        sign = 1.0 if digest[4] % 2 == 0 else -1.0
        vector[index] += sign
    norm = vector.norm()
    if norm > 0:
        vector = vector / norm
    return vector


class ToySelfAttention(nn.Module):
    """Multi-head self-attention with explicit, hookable Linear projections."""

    def __init__(self, hidden_dim: int, num_heads: int) -> None:
        super().__init__()
        if hidden_dim % num_heads != 0:
            raise ValueError("hidden_dim must be divisible by num_heads")
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads
        self.to_q = nn.Linear(hidden_dim, hidden_dim)
        self.to_k = nn.Linear(hidden_dim, hidden_dim)
        self.to_v = nn.Linear(hidden_dim, hidden_dim)
        self.out_proj = nn.Linear(hidden_dim, hidden_dim)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Attend over ``[B, N, H]`` tokens and apply the explicit output projection."""
        batch_size, sequence_length, hidden_dim = hidden_states.shape

        def split_heads(projection: nn.Linear) -> torch.Tensor:
            return (
                projection(hidden_states)
                .reshape(batch_size, sequence_length, self.num_heads, self.head_dim)
                .transpose(1, 2)
            )

        query = split_heads(self.to_q)
        key = split_heads(self.to_k)
        value = split_heads(self.to_v)
        attended = F.scaled_dot_product_attention(query, key, value)
        attended = attended.transpose(1, 2).reshape(batch_size, sequence_length, hidden_dim)
        return self.out_proj(attended)


class ToyDiTBlock(nn.Module):
    """A small pre-norm transformer block with patchable attention/FFN projections."""

    def __init__(self, hidden_dim: int, num_heads: int) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.attn = ToySelfAttention(hidden_dim, num_heads)
        self.norm2 = nn.LayerNorm(hidden_dim)
        self.ffn = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 2),
            nn.GELU(),
            nn.Linear(hidden_dim * 2, hidden_dim),
        )

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Apply self-attention and FFN residuals to ``[B, N, H]`` states."""
        normalized = self.norm1(hidden_states)
        hidden_states = hidden_states + self.attn(normalized)
        return hidden_states + self.ffn(self.norm2(hidden_states))


class ToyFlowDiT(nn.Module):
    """A conditional velocity predictor over ``[B, N, C]`` toy latent tokens."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        if len(config.latent_shape) != 2:
            raise ValueError("Toy latent_shape must be [num_tokens, latent_dim]")
        self.latent_dim = int(config.latent_shape[1])
        self.hidden_dim = config.hidden_dim
        self.input_proj = nn.Linear(self.latent_dim, config.hidden_dim)
        self.prompt_proj = nn.Linear(config.prompt_dim, config.hidden_dim)
        self.time_proj = nn.Linear(1, config.hidden_dim)
        self.blocks = nn.ModuleList(
            [ToyDiTBlock(config.hidden_dim, config.num_heads) for _ in range(config.num_blocks)]
        )
        self.output_norm = nn.LayerNorm(config.hidden_dim)
        self.output_proj = nn.Linear(config.hidden_dim, self.latent_dim)

    def forward(
        self, x_t: torch.Tensor, sigmas: torch.Tensor, prompt_embeddings: torch.Tensor
    ) -> torch.Tensor:
        """Predict velocity from latents ``[B,N,C]``, sigmas ``[B]``, prompts ``[B,D]``."""
        if x_t.ndim != 3 or x_t.shape[-1] != self.latent_dim:
            raise ValueError(f"Expected [B, N, {self.latent_dim}] latents, got {x_t.shape}")
        if prompt_embeddings.ndim == 3:
            prompt_embeddings = prompt_embeddings.mean(dim=1)
        if prompt_embeddings.shape != (x_t.shape[0], self.prompt_proj.in_features):
            raise ValueError(
                f"Expected prompt shape {(x_t.shape[0], self.prompt_proj.in_features)}, "
                f"got {prompt_embeddings.shape}"
            )
        hidden_states = self.input_proj(x_t)
        condition = self.prompt_proj(prompt_embeddings) + self.time_proj(sigmas.reshape(-1, 1))
        hidden_states = hidden_states + condition.unsqueeze(1)
        for block in self.blocks:
            hidden_states = block(hidden_states)
        return self.output_proj(self.output_norm(hidden_states))


class ToyFlowDiTAdapter:
    """CPU/MPS/CUDA adapter implementing the explicit toy Euler flow convention."""

    def __init__(self, config: ModelConfig) -> None:
        self.config = config
        self.device = resolve_device(config.device)
        self.dtype = resolve_dtype(config.dtype, self.device)
        self.model = ToyFlowDiT(config).to(device=self.device, dtype=self.dtype)

    @property
    def transformer(self) -> nn.Module:
        """Expose the transformer for generic patch and quantization audits."""
        return self.model

    def encode_prompts(self, prompts: Sequence[str]) -> PromptEncoding:
        """Create stable CPU embeddings; empty text is the zero/negative embedding."""
        embeddings = torch.stack(
            [_toy_token_embedding(prompt, self.config.prompt_dim) for prompt in prompts]
        )
        negative = torch.stack([_toy_token_embedding("", self.config.prompt_dim) for _ in prompts])
        return PromptEncoding(embeddings=embeddings, negative_embeddings=negative)

    def predict_velocity(
        self,
        x_t: torch.Tensor,
        sigmas: torch.Tensor,
        encoding: PromptEncoding,
        guidance_scale: float = 1.0,
    ) -> torch.Tensor:
        """Predict conditional velocity, optionally applying explicit classifier-free guidance."""
        if guidance_scale < 1.0:
            raise ValueError("guidance_scale must be >= 1 for consistent CFG semantics")
        x_t = x_t.to(device=self.device, dtype=self.dtype)
        sigmas = sigma_batch(sigmas, x_t.shape[0], self.device, self.dtype)
        local = encoding.to(self.device)
        embeddings = local.embeddings.to(dtype=self.dtype)
        conditional = self.model(x_t, sigmas, embeddings)
        if guidance_scale == 1.0:
            return conditional
        if local.negative_embeddings is None:
            raise ValueError("CFG requires negative_embeddings in the prompt encoding")
        negative = self.model(x_t, sigmas, local.negative_embeddings.to(dtype=self.dtype))
        return negative + guidance_scale * (conditional - negative)

    def target_blocks(self) -> List[str]:
        """Return all toy transformer block names."""
        return [f"blocks.{index}" for index in range(len(self.model.blocks))]

    def get_submodule(self, name: str) -> nn.Module:
        """Resolve a module inside the toy transformer."""
        return self.model.get_submodule(name)

    def replace_transformer(self, module: nn.Module) -> None:
        """Restore the toy transformer without downcasting mixed-dtype buffers."""
        self.model = module.to(device=self.device)

    def flow_state(self, sample: TrajectorySample, sigmas: torch.Tensor) -> torch.Tensor:
        """Construct ``(1-sigma)*x_1 + sigma*x_0`` on the model device."""
        x_0 = sample.x_0.to(device=self.device, dtype=self.dtype)
        x_1 = sample.x_1.to(device=self.device, dtype=self.dtype)
        sigma = sigma_batch(sigmas, x_0.shape[0], self.device, self.dtype)
        return rectified_flow_state(x_0, x_1, sigma)

    def velocity_target(self, sample: TrajectorySample) -> torch.Tensor:
        """Return the path derivative ``x_0 - x_1`` on the model device."""
        x_0 = sample.x_0.to(device=self.device, dtype=self.dtype)
        x_1 = sample.x_1.to(device=self.device, dtype=self.dtype)
        return rectified_flow_target(x_0, x_1)

    def initial_noise(self, prompt_id: str, seed: int) -> torch.Tensor:
        """Create fixed ``[1, N, C]`` initial noise for a stable prompt ID."""
        noise = fixed_noise(prompt_id, seed, [1, *self.config.latent_shape])
        return noise.to(device=self.device, dtype=self.dtype)

    def generate_latents(
        self,
        encoding: PromptEncoding,
        initial_noise: torch.Tensor,
        num_inference_steps: int,
        guidance_scale: float,
    ) -> torch.Tensor:
        """Integrate velocity from sigma one to zero with deterministic Euler steps."""
        if num_inference_steps <= 0:
            raise ValueError("num_inference_steps must be positive")
        latents = initial_noise.to(device=self.device, dtype=self.dtype)
        batch_size = latents.shape[0]
        if encoding.embeddings.shape[0] != batch_size:
            raise ValueError("Encoding and initial-noise batch sizes must match")
        schedule = torch.linspace(
            1.0, 0.0, num_inference_steps + 1, device=self.device, dtype=self.dtype
        )
        with torch.no_grad():
            for index in range(num_inference_steps):
                sigma = schedule[index].expand(batch_size)
                velocity = self.predict_velocity(
                    latents, sigma, encoding, guidance_scale=guidance_scale
                )
                latents = latents + (schedule[index + 1] - schedule[index]) * velocity
        return latents

    def decode_latents(self, latents: torch.Tensor) -> List[object]:
        """Return CPU latent tensors; toy tensors are not presented as real images."""
        return [latents.detach().cpu()]

    def release_text_encoders(self) -> None:
        """Toy prompt hashing has no text encoder to release."""

    def scheduler_metadata(self) -> Dict[str, object]:
        """Describe the exact toy path and Euler update."""
        return {
            "class": "ToyEulerFlowScheduler",
            "config": {"prediction_type": "velocity", "timestep_spacing": "linear"},
            "sigma_convention": "0=clean, 1=noise; x_sigma=(1-sigma)*x_1+sigma*x_0",
            "velocity_target": "dx/dsigma=x_0-x_1",
        }

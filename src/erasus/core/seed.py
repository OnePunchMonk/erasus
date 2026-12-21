"""Strict seeding and stable per-prompt initial-noise utilities."""

from __future__ import annotations

import hashlib
import random
from typing import Dict, Sequence, Tuple

import numpy as np
import torch


def stable_seed(seed: int, key: str) -> int:
    """Derive a platform-independent 63-bit seed from a run seed and stable key."""
    digest = hashlib.sha256(f"{seed}:{key}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") & ((1 << 63) - 1)


def seed_everything(seed: int, deterministic: bool = True) -> None:
    """Seed Python, NumPy, and Torch and request deterministic Torch algorithms."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
    if deterministic:
        torch.use_deterministic_algorithms(True)


def fixed_noise(
    prompt_id: str,
    seed: int,
    shape: Sequence[int],
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Create the same CPU initial-noise tensor for a prompt on every run."""
    generator = torch.Generator(device="cpu")
    generator.manual_seed(stable_seed(seed, f"initial-noise:{prompt_id}"))
    return torch.randn(tuple(shape), generator=generator, dtype=dtype)


def shared_initial_latents(
    prompt_ids: Sequence[str],
    seed: int,
    shape: Sequence[int],
    dtype: torch.dtype = torch.float32,
) -> Dict[str, torch.Tensor]:
    """Create independent but exactly reproducible initial latents keyed by prompt ID."""
    if len(prompt_ids) != len(set(prompt_ids)):
        raise ValueError("Prompt IDs must be unique when creating initial latents")
    return {prompt_id: fixed_noise(prompt_id, seed, shape, dtype=dtype) for prompt_id in prompt_ids}


def resolve_device(requested: str) -> torch.device:
    """Resolve CPU/CUDA/MPS explicitly and fail rather than silently changing device."""
    device = torch.device(requested)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but torch.cuda.is_available() is False")
    if device.type == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS was requested but torch.backends.mps.is_available() is False")
    return device


def resolve_dtype(name: str, device: torch.device) -> torch.dtype:
    """Resolve a configured dtype without silent mixed-precision fallback."""
    dtypes = {
        "float32": torch.float32,
        "fp32": torch.float32,
        "float16": torch.float16,
        "fp16": torch.float16,
        "bfloat16": torch.bfloat16,
        "bf16": torch.bfloat16,
    }
    if name not in dtypes:
        raise ValueError(f"Unknown dtype {name!r}; choose from {sorted(dtypes)}")
    dtype = dtypes[name]
    if device.type == "cpu" and dtype == torch.float16:
        raise RuntimeError("Float16 CPU execution is not supported; configure bfloat16 or float32")
    return dtype


def sigma_batch(
    sigma: float | torch.Tensor,
    batch_size: int,
    device: torch.device,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Return a ``[B]`` sigma tensor for broadcasting over a latent trajectory."""
    tensor = torch.as_tensor(sigma, device=device, dtype=dtype)
    if tensor.ndim == 0:
        tensor = tensor.expand(batch_size)
    if tensor.shape != (batch_size,):
        raise ValueError(f"Expected sigma shape {(batch_size,)}, got {tuple(tensor.shape)}")
    return tensor


def broadcast_sigma(sigma: torch.Tensor, reference: torch.Tensor) -> torch.Tensor:
    """Reshape ``[B]`` sigma values to broadcast over ``[B, ...]`` latents."""
    return sigma.reshape(sigma.shape[0], *([1] * (reference.ndim - 1)))


def trajectory_shape(latent_shape: Sequence[int], batch_size: int = 1) -> Tuple[int, ...]:
    """Validate and prepend a batch dimension to a configured toy latent shape."""
    if not latent_shape or any(int(dimension) <= 0 for dimension in latent_shape):
        raise ValueError(f"Invalid latent shape: {list(latent_shape)}")
    return (batch_size, *(int(dimension) for dimension in latent_shape))

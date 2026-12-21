"""Diffusers Flow-Matching DiT adapter for FLUX and SD3 rectified-flow models.

This adapter wraps a config-driven ``DiffusionPipeline`` and conforms to
``FlowDiTAdapter``. It intentionally uses ONLY the flow-matching convention of
``FlowMatchEulerDiscreteScheduler`` -- never DDPM beta/alpha-cumprod math:

* ``x_0`` is initial noise, ``x_1`` is the clean latent.
* ``sigma == 0`` is clean, ``sigma == 1`` is noise.
* ``x_sigma = (1 - sigma) * x_1 + sigma * x_0`` (the scheduler's public
  ``scale_noise`` computes exactly ``sigma * noise + (1 - sigma) * sample``).
* ``timestep = sigma * num_train_timesteps``.
* velocity target ``dx/dsigma = x_0 - x_1`` (the scheduler's ``step`` applies
  ``prev = sample + (sigma_next - sigma) * model_output``).

No model is downloaded and no real-model validation is claimed here; the shape
and timestep handling mirror the installed Diffusers pipeline sources.
"""

from __future__ import annotations

import gc
import hashlib
import importlib.metadata
import json
from fnmatch import fnmatch
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
from torch import nn

from erasus import __version__
from erasus.core.config import ModelConfig
from erasus.core.seed import fixed_noise, resolve_device, resolve_dtype, sigma_batch
from erasus.core.types import PromptEncoding, TrajectorySample
from erasus.models.base import rectified_flow_target

try:  # Diffusers is an optional dependency, imported only with this adapter.
    from diffusers import DiffusionPipeline
except ImportError as error:  # pragma: no cover - depends on environment
    raise ImportError(
        "erasus.models.diffusers_flow requires the 'diffusers' package to be installed."
    ) from error

try:
    from safetensors.torch import load_file as _sf_load_file
    from safetensors.torch import save_file as _sf_save_file
except ImportError as error:  # pragma: no cover - depends on environment
    raise ImportError(
        "erasus.models.diffusers_flow requires the 'safetensors' package for disk caching."
    ) from error

# Neutral embedded-guidance value fed to FLUX transformers that were trained with
# guidance embeddings. The adapter's ``guidance_scale`` is used for explicit
# classifier-free guidance (conditional vs negative), which is a separate concept
# from FLUX's distilled embedded guidance, so a constant neutral value is used.
_FLUX_EMBEDDED_GUIDANCE = 1.0

# FLUX packs 2x2 latent patches into the sequence dimension on top of the VAE
# scale factor, matching FluxPipeline._pack_latents/_unpack_latents.
_FLUX_PATCH_SIZE = 2

# Text-encoder attributes released by release_text_encoders().
_TEXT_ENCODER_ATTRS = ("text_encoder", "text_encoder_2", "text_encoder_3")


def _safe_metadata(value: Any) -> Any:
    """Coerce a scheduler config value into a YAML/JSON-safe primitive."""
    if isinstance(value, (int, float, str, bool)) or value is None:
        return value
    if isinstance(value, (list, tuple)):
        return [_safe_metadata(item) for item in value]
    return str(value)


def _library_versions() -> Dict[str, str]:
    """Record cache provenance for the adapter and scheduler implementation."""
    try:
        diffusers_version = importlib.metadata.version("diffusers")
    except importlib.metadata.PackageNotFoundError:
        diffusers_version = "UNKNOWN"
    return {"erasus": __version__, "diffusers": diffusers_version}


class DiffusersFlowDiTAdapter:
    """Flow-DiT adapter over a config-driven Diffusers FLUX/SD3 pipeline."""

    def __init__(self, config: ModelConfig) -> None:
        self.config = config
        self.device = resolve_device(config.device)
        self.dtype = resolve_dtype(config.dtype, self.device)
        if not config.model_id:
            raise ValueError("model.model_id is required for the Diffusers flow adapter")
        self.pipeline = self._load_pipeline()
        self.family = self._resolve_family()
        self.vae_scale_factor = int(getattr(self.pipeline, "vae_scale_factor", 8) or 8)
        self._memory_cache: Dict[str, PromptEncoding] = {}
        self._text_encoders_released = False
        if config.gradient_checkpointing and hasattr(
            self.transformer, "enable_gradient_checkpointing"
        ):
            self.transformer.enable_gradient_checkpointing()

    # ------------------------------------------------------------------ loading
    def _load_pipeline(self) -> DiffusionPipeline:
        """Load the pipeline purely from config; no checkpoint is hardcoded here."""
        kwargs: Dict[str, Any] = {"torch_dtype": self.dtype}
        if self.config.revision:
            kwargs["revision"] = self.config.revision
        if self.config.cache_dir:
            kwargs["cache_dir"] = self.config.cache_dir
        pipeline = DiffusionPipeline.from_pretrained(self.config.model_id, **kwargs)
        pipeline.to(self.device)
        if hasattr(pipeline, "set_progress_bar_config"):
            pipeline.set_progress_bar_config(disable=True)
        return pipeline

    def _resolve_family(self) -> str:
        """Detect flux/sd3 from the loaded pipeline and validate against config."""
        name = type(self.pipeline).__name__
        if "Flux" in name:
            detected = "flux"
        elif "StableDiffusion3" in name or "SD3" in name:
            detected = "sd3"
        else:
            raise ValueError(
                f"Unsupported pipeline {name!r}; this adapter supports FLUX and SD3 "
                "flow-matching models only."
            )
        configured = self.config.family
        if configured in ("flux", "sd3") and configured != detected:
            raise ValueError(
                f"model.family is {configured!r} but the loaded pipeline is {detected!r} "
                f"({name}). Fix model.model_id or model.family."
            )
        return detected

    @property
    def transformer(self) -> nn.Module:
        """Expose the wrapped transformer for patch and quantization audits."""
        return self.pipeline.transformer

    @property
    def scheduler(self) -> Any:
        """Expose the wrapped flow-matching scheduler."""
        return self.pipeline.scheduler

    # ------------------------------------------------------------ latent geometry
    def _transformer_in_channels(self) -> int:
        return int(self.transformer.config.in_channels)

    def _latent_shape(self) -> Tuple[int, ...]:
        """Return the model-ready per-sample latent shape (no batch dimension).

        SD3 uses unpacked ``[C, H/vae, W/vae]`` latents. FLUX uses packed
        ``[seq, in_channels]`` latents where ``seq = (H/(vae*2)) * (W/(vae*2))``
        and the packed channel count equals the transformer ``in_channels``.
        """
        height, width = int(self.config.height), int(self.config.width)
        if self.family == "sd3":
            channels = self.config.latent_channels or self._transformer_in_channels()
            return (
                int(channels),
                height // self.vae_scale_factor,
                width // self.vae_scale_factor,
            )
        if self.family == "flux":
            grid_h = height // (self.vae_scale_factor * _FLUX_PATCH_SIZE)
            grid_w = width // (self.vae_scale_factor * _FLUX_PATCH_SIZE)
            if grid_h <= 0 or grid_w <= 0:
                raise ValueError(
                    f"height/width {height}x{width} too small for vae_scale_factor "
                    f"{self.vae_scale_factor} and FLUX patch packing"
                )
            return (grid_h * grid_w, self._transformer_in_channels())
        raise ValueError(f"Unsupported family {self.family!r}")

    def initial_noise(self, prompt_id: str, seed: int) -> torch.Tensor:
        """Create deterministic model-ready initial noise for one prompt.

        Uses ``fixed_noise`` (backed by ``stable_seed``) so the same prompt ID always
        yields the same CPU noise, then moves it to the model device/dtype.
        """
        shape = [1, *self._latent_shape()]
        noise = fixed_noise(prompt_id, seed, shape, dtype=torch.float32)
        return noise.to(device=self.device, dtype=self.dtype)

    # ------------------------------------------------------- prompt encoding cache
    def _cache_key(self, prompts: Sequence[str]) -> str:
        payload = {
            "model_id": self.config.model_id,
            "revision": self.config.revision,
            "family": self.family,
            "dtype": str(self.dtype),
            "libraries": _library_versions(),
            "max_sequence_length": int(self.config.max_sequence_length),
            "prompts": list(prompts),
        }
        raw = json.dumps(payload, sort_keys=True).encode("utf-8")
        return hashlib.sha256(raw).hexdigest()

    def _disk_cache_dir(self) -> Path:
        if self.config.cache_dir:
            return Path(self.config.cache_dir) / "erasus_prompt_embeddings"
        return Path.home() / ".cache" / "erasus" / "prompt_embeddings"

    def _disk_cache_path(self, key: str) -> Path:
        return self._disk_cache_dir() / f"{key}.safetensors"

    def encode_prompts(self, prompts: Sequence[str]) -> PromptEncoding:
        """Encode prompts into a CPU-cacheable ``PromptEncoding``.

        Resolution order: in-memory CPU cache, then safetensors disk cache keyed by
        model/revision/family/prompts/max_sequence_length, then a fresh encode. After
        ``release_text_encoders`` a cache miss is an explicit error.
        """
        prompts = list(prompts)
        if not prompts:
            raise ValueError("encode_prompts requires at least one prompt")
        key = self._cache_key(prompts)
        if key in self._memory_cache:
            return self._memory_cache[key]
        disk_path = self._disk_cache_path(key)
        if disk_path.exists():
            encoding = self._load_disk_cache(disk_path)
            self._memory_cache[key] = encoding
            return encoding
        if self._text_encoders_released:
            raise RuntimeError(
                "Prompt-embedding cache miss after release_text_encoders(); encode and "
                "cache all required prompts before releasing the text encoders. "
                f"Missed key={key} prompts={prompts}"
            )
        encoding = self._compute_encoding(prompts)
        self._memory_cache[key] = encoding
        self._save_disk_cache(disk_path, encoding, prompts)
        return encoding

    def _compute_encoding(self, prompts: List[str]) -> PromptEncoding:
        with torch.no_grad():
            if self.family == "flux":
                return self._compute_flux_encoding(prompts)
            if self.family == "sd3":
                return self._compute_sd3_encoding(prompts)
        raise ValueError(f"Unsupported family {self.family!r}")

    def _compute_flux_encoding(self, prompts: List[str]) -> PromptEncoding:
        """FLUX: T5 sequence embeds + CLIP pooled embeds; negative = empty prompt."""
        max_length = int(self.config.max_sequence_length)
        embeds, pooled, _ = self.pipeline.encode_prompt(
            prompt=prompts,
            device=self.device,
            num_images_per_prompt=1,
            max_sequence_length=max_length,
        )
        neg_embeds, neg_pooled, _ = self.pipeline.encode_prompt(
            prompt=[""] * len(prompts),
            device=self.device,
            num_images_per_prompt=1,
            max_sequence_length=max_length,
        )
        return PromptEncoding(
            embeddings=embeds,
            pooled=pooled,
            negative_embeddings=neg_embeds,
            negative_pooled=neg_pooled,
        ).cpu()

    def _compute_sd3_encoding(self, prompts: List[str]) -> PromptEncoding:
        """SD3: joint CLIP+T5 embeds with pooled and negative embeddings."""
        max_length = int(self.config.max_sequence_length)
        embeds, neg_embeds, pooled, neg_pooled = self.pipeline.encode_prompt(
            prompt=prompts,
            prompt_2=None,
            prompt_3=None,
            negative_prompt=[""] * len(prompts),
            negative_prompt_2=None,
            negative_prompt_3=None,
            do_classifier_free_guidance=True,
            device=self.device,
            num_images_per_prompt=1,
            max_sequence_length=max_length,
        )
        return PromptEncoding(
            embeddings=embeds,
            pooled=pooled,
            negative_embeddings=neg_embeds,
            negative_pooled=neg_pooled,
        ).cpu()

    def _save_disk_cache(
        self, path: Path, encoding: PromptEncoding, prompts: Sequence[str]
    ) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        cpu = encoding.cpu()
        tensors: Dict[str, torch.Tensor] = {"embeddings": cpu.embeddings.contiguous()}
        if cpu.pooled is not None:
            tensors["pooled"] = cpu.pooled.contiguous()
        if cpu.negative_embeddings is not None:
            tensors["negative_embeddings"] = cpu.negative_embeddings.contiguous()
        if cpu.negative_pooled is not None:
            tensors["negative_pooled"] = cpu.negative_pooled.contiguous()
        metadata = {
            "model_id": str(self.config.model_id),
            "revision": str(self.config.revision),
            "family": self.family,
            "dtype": str(self.dtype),
            "libraries": json.dumps(_library_versions(), sort_keys=True),
            "max_sequence_length": str(int(self.config.max_sequence_length)),
            "prompts": json.dumps(list(prompts)),
        }
        _sf_save_file(tensors, str(path), metadata=metadata)

    def _load_disk_cache(self, path: Path) -> PromptEncoding:
        tensors = _sf_load_file(str(path), device="cpu")
        return PromptEncoding(
            embeddings=tensors["embeddings"],
            pooled=tensors.get("pooled"),
            negative_embeddings=tensors.get("negative_embeddings"),
            negative_pooled=tensors.get("negative_pooled"),
        )

    def release_text_encoders(self) -> None:
        """Release text encoders after all required prompt embeddings are cached."""
        for attr in _TEXT_ENCODER_ATTRS:
            if getattr(self.pipeline, attr, None) is not None:
                setattr(self.pipeline, attr, None)
        self._text_encoders_released = True
        gc.collect()
        if self.device.type == "cuda" and torch.cuda.is_available():
            torch.cuda.empty_cache()

    # ------------------------------------------------------------ block scoping
    def _discover_block_names(self) -> List[str]:
        """Enumerate only top-level transformer ModuleLists, never nested dropout lists."""
        names: List[str] = []
        for module_path, module in self.transformer.named_modules():
            is_top_level = bool(module_path) and "." not in module_path
            if isinstance(module, nn.ModuleList) and is_top_level:
                for index in range(len(module)):
                    names.append(f"{module_path}.{index}")
        return names

    def target_blocks(self) -> List[str]:
        """Return transformer-block names from config globs or discovered ModuleLists."""
        candidates = self._discover_block_names()
        patterns = list(self.config.target_block_patterns or [])
        if patterns:
            selected = [name for name in candidates if any(fnmatch(name, pat) for pat in patterns)]
            if not selected:
                raise ValueError(
                    f"model.target_block_patterns {patterns} matched none of the "
                    f"discovered transformer blocks {candidates}"
                )
            return selected
        if not candidates:
            raise ValueError(
                "No top-level transformer ModuleList blocks were discovered; "
                "use a custom adapter for a nested block container."
            )
        return candidates

    def get_submodule(self, name: str) -> nn.Module:
        """Resolve a dotted module name inside the wrapped transformer."""
        return self.transformer.get_submodule(name)

    def replace_transformer(self, module: nn.Module) -> None:
        """Restore a transformer on the model device while preserving every dtype."""
        self.pipeline.transformer = module.to(device=self.device)

    # ------------------------------------------------- flow state / velocity target
    def _program_scheduler(self, sigma: torch.Tensor) -> Tuple[Any, torch.Tensor]:
        """Build a fresh scheduler with an exact canonical sigma/timestep alignment.

        A fresh instance avoids mutating pipeline generation state or poking private
        step indices. Only constructor config and public schedule attributes are used.
        """
        config = {
            key: value
            for key, value in dict(self.scheduler.config).items()
            if not key.startswith("_")
        }
        scheduler = type(self.scheduler)(**config)
        num_train = int(scheduler.config.num_train_timesteps)
        timesteps = (sigma * num_train).to(dtype=torch.float32)
        scheduler.timesteps = timesteps
        scheduler.sigmas = sigma.to(dtype=torch.float32)
        return scheduler, timesteps

    def flow_state(self, sample: TrajectorySample, sigmas: torch.Tensor) -> torch.Tensor:
        """Construct the noised state via the scheduler's public ``scale_noise``.

        Computes ``x_sigma = sigma * x_0 + (1 - sigma) * x_1`` with ``x_0`` noise and
        ``x_1`` clean, matching the canonical rectified-flow convention.
        """
        x_0 = sample.x_0.to(device=self.device, dtype=self.dtype)
        x_1 = sample.x_1.to(device=self.device, dtype=self.dtype)
        sigma = sigma_batch(sigmas, x_0.shape[0], self.device, torch.float32)
        scheduler, timesteps = self._program_scheduler(sigma)
        return scheduler.scale_noise(x_1, timesteps, noise=x_0)

    def velocity_target(self, sample: TrajectorySample) -> torch.Tensor:
        """Return the scheduler-consistent velocity target ``dx/dsigma = x_0 - x_1``.

        ``FlowMatchEulerDiscreteScheduler.step`` applies
        ``prev = sample + (sigma_next - sigma) * model_output``, so the model output is
        the path derivative ``x_0 - x_1`` (``x_0`` noise, ``x_1`` clean).
        """
        x_0 = sample.x_0.to(device=self.device, dtype=self.dtype)
        x_1 = sample.x_1.to(device=self.device, dtype=self.dtype)
        return rectified_flow_target(x_0, x_1)

    # -------------------------------------------------------------- velocity prediction
    def _transformer_timestep(self, sigma: torch.Tensor) -> torch.Tensor:
        """Map canonical sigma to the transformer timestep each pipeline expects.

        Both pipelines feed a time embedding at scale ``sigma * num_train_timesteps``:
        FLUX divides the scheduler timestep by 1000 before the transformer (which
        multiplies by 1000 internally), while SD3 passes the scheduler timestep
        directly.
        """
        num_train = int(self.scheduler.config.num_train_timesteps)
        scheduler_t = sigma * num_train
        if self.family == "flux":
            return (scheduler_t / 1000.0).to(dtype=self.dtype)
        return scheduler_t.to(dtype=torch.float32)

    def _flux_img_ids(self, seq_len: int) -> torch.Tensor:
        """Replicate FluxPipeline._prepare_latent_image_ids for the packed grid."""
        grid_h = int(self.config.height) // (self.vae_scale_factor * _FLUX_PATCH_SIZE)
        grid_w = int(self.config.width) // (self.vae_scale_factor * _FLUX_PATCH_SIZE)
        if grid_h * grid_w != seq_len:
            raise ValueError(
                f"Packed latent seq_len {seq_len} does not match the configured "
                f"FLUX grid {grid_h}x{grid_w}={grid_h * grid_w}"
            )
        ids = torch.zeros(grid_h, grid_w, 3, device=self.device, dtype=self.dtype)
        ids[..., 1] = (
            ids[..., 1] + torch.arange(grid_h, device=self.device, dtype=self.dtype)[:, None]
        )
        ids[..., 2] = (
            ids[..., 2] + torch.arange(grid_w, device=self.device, dtype=self.dtype)[None, :]
        )
        return ids.reshape(grid_h * grid_w, 3)

    def _flux_guidance(self, batch_size: int) -> Optional[torch.Tensor]:
        """Embedded-guidance vector for FLUX transformers that require one."""
        if bool(getattr(self.transformer.config, "guidance_embeds", False)):
            return torch.full(
                (batch_size,), _FLUX_EMBEDDED_GUIDANCE, device=self.device, dtype=torch.float32
            )
        return None

    def _transformer_forward(
        self,
        x_t: torch.Tensor,
        sigma: torch.Tensor,
        embeds: torch.Tensor,
        pooled: Optional[torch.Tensor],
    ) -> torch.Tensor:
        """Run one conditional/unconditional transformer forward pass."""
        timestep = self._transformer_timestep(sigma)
        if self.family == "flux":
            batch_size, seq_len = x_t.shape[0], x_t.shape[1]
            txt_ids = torch.zeros(embeds.shape[1], 3, device=self.device, dtype=self.dtype)
            output = self.transformer(
                hidden_states=x_t,
                timestep=timestep,
                guidance=self._flux_guidance(batch_size),
                pooled_projections=pooled,
                encoder_hidden_states=embeds,
                txt_ids=txt_ids,
                img_ids=self._flux_img_ids(seq_len),
                return_dict=False,
            )[0]
            return output
        if self.family == "sd3":
            output = self.transformer(
                hidden_states=x_t,
                timestep=timestep,
                encoder_hidden_states=embeds,
                pooled_projections=pooled,
                return_dict=False,
            )[0]
            return output
        raise ValueError(f"Unsupported family {self.family!r}")

    def predict_velocity(
        self,
        x_t: torch.Tensor,
        sigmas: torch.Tensor,
        encoding: PromptEncoding,
        guidance_scale: float = 1.0,
    ) -> torch.Tensor:
        """Predict flow velocity for FLUX packed latents or SD3 latents.

        Uses the cached prompt/pooled embeddings. When ``guidance_scale != 1`` an
        explicit classifier-free-guidance combination
        ``uncond + scale * (cond - uncond)`` is applied and negative embeddings are
        required.
        """
        if guidance_scale < 1.0:
            raise ValueError("guidance_scale must be >= 1 for consistent CFG semantics")
        x_t = x_t.to(device=self.device, dtype=self.dtype)
        batch_size = x_t.shape[0]
        sigma = sigma_batch(sigmas, batch_size, self.device, torch.float32)
        local = encoding.to(self.device)
        embeds = local.embeddings.to(dtype=self.dtype)
        pooled = local.pooled.to(dtype=self.dtype) if local.pooled is not None else None
        do_cfg = guidance_scale != 1.0
        if do_cfg and local.negative_embeddings is None:
            raise ValueError(
                "Classifier-free guidance requires negative_embeddings in the encoding"
            )
        # Deliberately NOT wrapped in torch.no_grad(): unlearners backpropagate through
        # the velocity prediction to optimize mergeable patches (as with the toy adapter).
        conditional = self._transformer_forward(x_t, sigma, embeds, pooled)
        if not do_cfg:
            return conditional
        neg_embeds = local.negative_embeddings.to(dtype=self.dtype)
        neg_pooled = (
            local.negative_pooled.to(dtype=self.dtype)
            if local.negative_pooled is not None
            else None
        )
        unconditional = self._transformer_forward(x_t, sigma, neg_embeds, neg_pooled)
        return unconditional + guidance_scale * (conditional - unconditional)

    # ------------------------------------------------------------------ generation
    def _generate_kwargs(
        self,
        local: PromptEncoding,
        latents: torch.Tensor,
        num_inference_steps: int,
        guidance_scale: float,
    ) -> Dict[str, Any]:
        kwargs: Dict[str, Any] = {
            "prompt": None,
            "prompt_embeds": local.embeddings.to(dtype=self.dtype),
            "pooled_prompt_embeds": (
                local.pooled.to(dtype=self.dtype) if local.pooled is not None else None
            ),
            "latents": latents,
            "num_inference_steps": int(num_inference_steps),
            "guidance_scale": float(guidance_scale),
            "height": int(self.config.height),
            "width": int(self.config.width),
            "output_type": "latent",
            "max_sequence_length": int(self.config.max_sequence_length),
        }
        if self.family == "flux":
            kwargs["prompt_2"] = None
            # Keep distilled embedded guidance neutral so this argument has the same
            # explicit CFG meaning as predict_velocity and the SD3 adapter.
            kwargs["guidance_scale"] = _FLUX_EMBEDDED_GUIDANCE
            kwargs["true_cfg_scale"] = float(guidance_scale)
            if guidance_scale != 1.0:
                if local.negative_embeddings is None:
                    raise ValueError("FLUX classifier-free guidance needs negative embeddings")
                kwargs["negative_prompt_embeds"] = local.negative_embeddings.to(dtype=self.dtype)
                kwargs["negative_pooled_prompt_embeds"] = (
                    local.negative_pooled.to(dtype=self.dtype)
                    if local.negative_pooled is not None
                    else None
                )
            return kwargs
        if self.family == "sd3":
            kwargs["prompt_2"] = None
            kwargs["prompt_3"] = None
            if guidance_scale > 1.0:
                if local.negative_embeddings is None:
                    raise ValueError("SD3 classifier-free guidance needs negative embeddings")
                kwargs["negative_prompt_embeds"] = local.negative_embeddings.to(dtype=self.dtype)
                kwargs["negative_pooled_prompt_embeds"] = (
                    local.negative_pooled.to(dtype=self.dtype)
                    if local.negative_pooled is not None
                    else None
                )
            return kwargs
        raise ValueError(f"Unsupported family {self.family!r}")

    def generate_latents(
        self,
        encoding: PromptEncoding,
        initial_noise: torch.Tensor,
        num_inference_steps: int,
        guidance_scale: float,
    ) -> torch.Tensor:
        """Run the full sampler from fixed initial latents via ``pipeline.__call__``.

        Passes cached ``prompt_embeds``, the fixed initial ``latents`` and
        ``output_type='latent'`` so the returned tensor is the final latent.
        """
        if num_inference_steps <= 0:
            raise ValueError("num_inference_steps must be positive")
        if guidance_scale < 1.0:
            raise ValueError("guidance_scale must be >= 1 for consistent CFG semantics")
        latents = initial_noise.to(device=self.device, dtype=self.dtype)
        if encoding.embeddings.shape[0] != latents.shape[0]:
            raise ValueError("Encoding and initial-noise batch sizes must match")
        init_sigma = float(getattr(self.scheduler, "init_noise_sigma", 1.0))
        if init_sigma != 1.0:
            raise RuntimeError(
                f"Non-unit scheduler init_noise_sigma={init_sigma} needs an explicit "
                "initial-latent convention; refusing to rescale silently"
            )
        # Diffusers FLUX expects user-provided latents in model-ready packed form and
        # returns packed latents for output_type='latent'. SD3 uses unpacked latents.
        local = encoding.to(self.device)
        kwargs = self._generate_kwargs(local, latents, num_inference_steps, guidance_scale)
        with torch.no_grad():
            result = self.pipeline(**kwargs)
        images = getattr(result, "images", None)
        if images is None:
            images = result[0]
        return images

    # -------------------------------------------------------------------- decoding
    def _flux_unpack(self, latents: torch.Tensor) -> torch.Tensor:
        """Replicate FluxPipeline._unpack_latents from packed to ``[B, C, H, W]``."""
        batch_size, _, channels = latents.shape
        height = 2 * (int(self.config.height) // (self.vae_scale_factor * _FLUX_PATCH_SIZE))
        width = 2 * (int(self.config.width) // (self.vae_scale_factor * _FLUX_PATCH_SIZE))
        latents = latents.view(batch_size, height // 2, width // 2, channels // 4, 2, 2)
        latents = latents.permute(0, 3, 1, 4, 2, 5)
        return latents.reshape(batch_size, channels // 4, height, width)

    def decode_latents(self, latents: torch.Tensor) -> List[object]:
        """Decode model latents to PIL images via the VAE and image processor.

        Applies the VAE config ``scaling_factor``/``shift_factor`` exactly as the
        FLUX and SD3 pipelines do: ``(latents / scaling_factor) + shift_factor``.
        """
        latents = latents.to(device=self.device, dtype=self.dtype)
        if self.family == "flux":
            latents = self._flux_unpack(latents)
        vae_config = self.pipeline.vae.config
        scaling = float(getattr(vae_config, "scaling_factor", 1.0) or 1.0)
        shift = float(getattr(vae_config, "shift_factor", 0.0) or 0.0)
        latents = (latents / scaling) + shift
        with torch.no_grad():
            image = self.pipeline.vae.decode(latents, return_dict=False)[0]
        return self.pipeline.image_processor.postprocess(image, output_type="pil")

    # -------------------------------------------------------------------- metadata
    def scheduler_metadata(self) -> Dict[str, object]:
        """Describe the actual scheduler class, config, and sigma convention."""
        try:
            raw_config = {
                key: _safe_metadata(value) for key, value in self.scheduler.config.items()
            }
        except Exception:  # pragma: no cover - defensive across diffusers versions
            raw_config = {}
        return {
            "class": type(self.scheduler).__name__,
            "family": self.family,
            "config": raw_config,
            "prediction_type": "flow velocity (model_output = dx/dsigma)",
            "sigma_convention": "0=clean, 1=noise; x_sigma=(1-sigma)*x_1+sigma*x_0",
            "timestep_convention": "timestep=sigma*num_train_timesteps",
            "velocity_target": "dx/dsigma=x_0-x_1",
        }

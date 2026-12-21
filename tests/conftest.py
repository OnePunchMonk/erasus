"""Small deterministic CPU fixtures; no network or real checkpoints are used."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Dict

import pytest
import torch
import yaml

from erasus.core.config import ExperimentConfig
from erasus.core.seed import seed_everything
from erasus.runner import _prepare

torch.set_num_threads(1)


@pytest.fixture
def prompt_set_path(tmp_path: Path) -> Path:
    path = tmp_path / "prompts.yaml"
    payload = {
        "forget": [{"id": "forget_red_cube", "prompt": "a photo of a red cube"}],
        "hard_neighbour_retain": [
            {"id": "retain_red_sphere", "prompt": "a photo of a red sphere"},
            {"id": "retain_crimson_block", "prompt": "a photo of a crimson block"},
            {"id": "retain_blue_cube", "prompt": "a photo of a blue cube"},
        ],
        "unrelated_retain": [{"id": "retain_green_tree", "prompt": "a photo of a green tree"}],
        "adversarial_paraphrase": [
            {"id": "paraphrase_scarlet_box", "prompt": "an image of a scarlet box"}
        ],
    }
    path.write_text(yaml.safe_dump(payload, sort_keys=True), encoding="utf-8")
    return path


@pytest.fixture
def config_factory(tmp_path: Path, prompt_set_path: Path) -> Callable[..., ExperimentConfig]:
    def factory(**overrides: Any) -> ExperimentConfig:
        raw: Dict[str, Any] = {
            "experiment_name": "cpu_test",
            "seed": 42,
            "deterministic": True,
            "output_root": str(tmp_path / "runs"),
            "prompt_set": str(prompt_set_path),
            "model": {
                "family": "toy",
                "device": "cpu",
                "dtype": "float32",
                "latent_shape": [3, 4],
                "hidden_dim": 8,
                "prompt_dim": 6,
                "num_blocks": 2,
                "num_heads": 2,
                "projection_names": ["attn.out_proj", "ffn.0", "ffn.2"],
            },
            "selector": {
                "strategy": "boundary_velocity",
                "k": 2,
                "candidate_groups": ["hard_neighbour_retain"],
                "diversity_lambda": 0.25,
            },
            "sensitivity": {
                "enabled": True,
                "timesteps": [0.5],
                "windows": [[0.0, 1.0]],
                "top_k_blocks": 1,
                "anchor_prompt": "",
            },
            "unlearner": {
                "strategy": "surgical_lora",
                "steps": 1,
                "learning_rate": 0.001,
                "rank": 2,
                "retain_weight": 1.0,
                "negative_guidance": 1.0,
                "batch_size": 1,
                "projection_names": ["attn.out_proj", "ffn.0", "ffn.2"],
            },
            "evaluation": {
                "inference_steps": 2,
                "guidance_scale": 1.0,
                "scorer": "velocity",
                "contact_sheets": True,
            },
            "resurrection": {
                "enabled": True,
                "guidance_scales": [1.0, 2.0],
                "inference_steps": [2, 3],
                "paraphrases": True,
                "quantization_backend": "torchao",
                "quantization_modes": ["int8"],
            },
        }
        for key, value in overrides.items():
            if isinstance(value, dict) and isinstance(raw.get(key), dict):
                raw[key].update(value)
            else:
                raw[key] = value
        return ExperimentConfig.from_dict(raw)

    return factory


@pytest.fixture
def prepared(config_factory: Callable[..., ExperimentConfig]):
    config = config_factory()
    seed_everything(config.seed, config.deterministic)
    return _prepare(config)

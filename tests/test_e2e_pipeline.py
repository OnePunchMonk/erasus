"""Full CPU pipeline, all selectors, CLI, saved audit, and artifact checks."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
import yaml

from erasus.cli import main as cli_main
from erasus.runner import (
    _model_identity,
    audit_saved_patch,
    compare_runs,
    run_ablation,
    run_experiment,
)
from erasus.unlearners import PatchArtifact


def _assert_run_artifacts(run_dir: Path) -> None:
    required = [
        "resolved_config.yaml",
        "coreset_indices.json",
        "patch_artifact.safetensors",
        "metrics.json",
        "summary.md",
        "sensitivity.json",
    ]
    for name in required:
        assert (run_dir / name).is_file(), name
    patch = PatchArtifact.load(run_dir / "patch_artifact.safetensors")
    assert patch.target_modules
    coreset = json.loads((run_dir / "coreset_indices.json").read_text(encoding="utf-8"))
    assert len(coreset["prompt_ids"]) == len(set(coreset["prompt_ids"]))
    resolved = yaml.safe_load((run_dir / "resolved_config.yaml").read_text(encoding="utf-8"))
    assert resolved["environment"]["git_commit"]
    assert resolved["environment"]["scheduler"]["velocity_target"] == "dx/dsigma=x_0-x_1"


def test_all_selectors_single_variable_ablation(prepared, config_factory) -> None:
    config = config_factory(experiment_name="all_selectors")
    results = run_ablation(config, ["random", "clip_diverse", "boundary_velocity"])
    assert len(results) == 3
    for result in results:
        _assert_run_artifacts(result.run_dir)
        payload = json.loads((result.run_dir / "metrics.json").read_text(encoding="utf-8"))
        assert payload["metrics"]["erasure"]["metric"] == "latent_generation_gap_surrogate"
        assert payload["metrics"]["retention"]["groups"]["hard_neighbour_retain"]
        statuses = {check["name"]: check["status"] for check in payload["checks"]}
        assert statuses["cfg_guidance_sweep"] == "COMPLETED"
        assert statuses["denoising_step_sweep"] == "COMPLETED"
        assert statuses["adversarial_paraphrase_sweep"] == "COMPLETED"
        assert statuses["quantization_int8"] in {"SKIPPED", "COMPLETED", "FAILED"}
    comparison = Path(config.output_root) / "selector_ablation_comparison.json"
    assert comparison.is_file()
    assert comparison.with_suffix(".md").is_file()


def test_cli_run_saved_audit_and_compare(config_factory, tmp_path, capsys) -> None:
    config = config_factory(experiment_name="cli_e2e", output_root=str(tmp_path / "cli_runs"))
    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.safe_dump(config.to_dict(), sort_keys=True), encoding="utf-8")
    assert cli_main(["run", "--config", str(config_path)]) == 0
    run_dir = Path(capsys.readouterr().out.strip())
    _assert_run_artifacts(run_dir)

    assert cli_main(["audit", "--patch", str(run_dir / "patch_artifact.safetensors")]) == 0
    audit_dir = Path(capsys.readouterr().out.strip())
    audit_metrics = json.loads((audit_dir / "metrics.json").read_text(encoding="utf-8"))
    assert audit_metrics["metrics"]["audit_only"] is True
    assert audit_metrics["checks"]

    second = run_experiment(
        config_factory(
            experiment_name="cli_e2e_random",
            output_root=config.output_root,
            selector={"strategy": "random"},
        )
    )
    output = tmp_path / "comparison.json"
    assert cli_main(["compare", str(run_dir), str(second.run_dir), "--output", str(output)]) == 0
    assert output.is_file()
    assert output.with_suffix(".md").is_file()
    capsys.readouterr()


def test_model_identity_supports_bfloat16_and_mixed_buffers(prepared, config_factory) -> None:
    config = config_factory(model={"dtype": "bfloat16"})
    prepared.adapter.transformer.to(torch.bfloat16)
    prepared.adapter.transformer.register_buffer(
        "float64_buffer", torch.ones(1, dtype=torch.float64)
    )
    first = _model_identity(config.model, prepared.adapter)
    assert len(first["transformer_sha256"]) == 64
    prepared.adapter.transformer.float64_buffer.add_(1.0)
    second = _model_identity(config.model, prepared.adapter)
    assert first["transformer_sha256"] != second["transformer_sha256"]


def test_unlearner_window_override_controls_training_sigmas(config_factory) -> None:
    result = run_experiment(config_factory(unlearner={"timestep_window": [0.6, 0.8]}))
    patch = PatchArtifact.load(result.run_dir / "patch_artifact.safetensors")
    assert patch.timestep_window == (0.6, 0.8)
    assert patch.metadata["sigmas"] == [0.7]


def test_saved_audit_rejects_patch_model_mismatch(config_factory) -> None:
    source = run_experiment(config_factory(experiment_name="source"))
    other_config = config_factory(experiment_name="other", seed=123)
    with pytest.raises(ValueError, match="identity mismatch"):
        audit_saved_patch(other_config, source.run_dir / "patch_artifact.safetensors")


def test_compare_rejects_non_single_variable_runs(config_factory, tmp_path) -> None:
    first = run_experiment(config_factory(experiment_name="first"))
    second = run_experiment(config_factory(experiment_name="second", seed=123))
    try:
        compare_runs([first.run_dir, second.run_dir], tmp_path / "invalid.json")
    except ValueError as error:
        assert "besides selector.strategy" in str(error)
    else:
        raise AssertionError("compare accepted a seed change")

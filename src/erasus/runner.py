"""Reproducible experiment, saved-patch audit, and ablation orchestration."""

from __future__ import annotations

import copy
import hashlib
import importlib.metadata
import json
import platform
import shutil
import subprocess
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import torch
import yaml

from erasus import __version__
from erasus.core.config import ExperimentConfig, ModelConfig
from erasus.core.seed import seed_everything
from erasus.core.types import (
    CheckResult,
    EvalReport,
    PromptEncoding,
    PromptItem,
    PromptPool,
    SensitivityProfile,
    TrajectorySample,
)
from erasus.eval.erasure import (
    erasure_summary,
    load_external_scorer,
    measure_external_scores,
    measure_generation_gaps,
)
from erasus.eval.report import (
    write_image_comparisons,
    write_json,
    write_summary,
    write_yaml,
)
from erasus.eval.resurrection import ResurrectionAuditor, ResurrectionResult
from erasus.eval.retention import (
    LpipsStructureScorer,
    capture_velocities,
    load_structure_hook,
    measure_velocity_drift,
    retention_summary,
)
from erasus.models.base import FlowDiTAdapter
from erasus.models.toy_dit import ToyFlowDiTAdapter
from erasus.selectors import SelectorContext, SensitivityProfiler, build_selector
from erasus.unlearners import PatchArtifact, UnlearnContext, build_unlearner


@dataclass
class PreparedExperiment:
    """Cached model inputs shared by training and saved-patch audits."""

    adapter: FlowDiTAdapter
    pool: PromptPool
    samples: Dict[str, TrajectorySample]
    encodings: Dict[str, PromptEncoding]
    anchor_encoding: PromptEncoding
    prompt_path: Path
    prompt_sha256: str


@dataclass
class RunResult:
    """Location and in-memory report for one completed run."""

    run_dir: Path
    report: EvalReport


def build_adapter(config: ModelConfig) -> FlowDiTAdapter:
    """Construct the configured adapter without a plugin registry."""
    if config.family == "toy":
        return ToyFlowDiTAdapter(config)
    from erasus.models.diffusers_flow import DiffusersFlowDiTAdapter

    return DiffusersFlowDiTAdapter(config)


def run_experiment(config: ExperimentConfig, run_dir: Optional[str | Path] = None) -> RunResult:
    """Execute sensitivity, selection, unlearning, evaluation, and resurrection."""
    config.validate()
    prepared = _prepare(config)
    destination = _run_directory(config, run_dir)
    _write_resolved_config(destination, config, prepared.adapter)
    report = EvalReport()
    forget = prepared.pool.forget
    forget_ids = [item.id for item in forget]
    retain_groups = {
        name: prepared.pool.group(name) for name in ("hard_neighbour_retain", "unrelated_retain")
    }

    profile = _profile(prepared.adapter, prepared, config, forget_ids)
    write_json(destination / "sensitivity.json", profile.to_dict())
    selection = _select(prepared, config, profile, forget_ids)
    write_json(destination / "coreset_indices.json", selection.to_dict())

    active_window = (
        tuple(config.unlearner.timestep_window)
        if config.unlearner.timestep_window is not None
        else profile.timestep_window
    )
    sigmas = _training_sigmas(config, active_window)
    unlearner_context = UnlearnContext(
        samples=prepared.samples,
        encodings=prepared.encodings,
        forget_ids=forget_ids,
        retain_ids=selection.prompt_ids,
        anchor_encoding=prepared.anchor_encoding,
        config=config.unlearner,
        target_blocks=config.unlearner.target_blocks or profile.selected_blocks,
        projection_names=(config.unlearner.projection_names or config.model.projection_names),
        timestep_window=active_window,
        sigmas=sigmas,
    )
    artifact = build_unlearner(config.unlearner).unlearn(prepared.adapter, unlearner_context)
    model_identity = _model_identity(config.model, prepared.adapter)
    artifact.metadata["model_identity"] = model_identity
    artifact.save(destination / "patch_artifact.safetensors")

    scorer = None
    if config.evaluation.scorer != "velocity":
        try:
            scorer = load_external_scorer(config.evaluation, config.model.device)
        except ImportError as error:
            report.checks.append(
                CheckResult(
                    name="external_erasure_scorer",
                    status="SKIPPED",
                    reason=str(error),
                )
            )

    structure_hook, structure_check = _structure_hook(config)
    if structure_check is not None:
        report.checks.append(structure_check)

    try:
        original_gaps = measure_generation_gaps(
            prepared.adapter,
            prepared.samples,
            prepared.encodings,
            forget_ids,
            prepared.anchor_encoding,
            config.evaluation.inference_steps,
            config.evaluation.guidance_scale,
        )
        original_external = (
            measure_external_scores(
                prepared.adapter,
                prepared.samples,
                prepared.encodings,
                forget,
                scorer,
                config.evaluation.inference_steps,
                config.evaluation.guidance_scale,
            )
            if scorer is not None
            else None
        )
        captures = {
            group: capture_velocities(
                prepared.adapter,
                prepared.samples,
                prepared.encodings,
                [item.id for item in prompts],
                config.sensitivity.timesteps,
            )
            for group, prompts in retain_groups.items()
        }
        structure_before = _capture_structure_images(
            prepared.adapter, prepared, retain_groups, structure_hook
        )
        if structure_hook is not None and not structure_before:
            report.checks.append(
                CheckResult(
                    name="structure_retention",
                    status="SKIPPED",
                    reason="No retain prompts configured",
                )
            )

        artifact.merge(prepared.adapter)
        patched_gaps = measure_generation_gaps(
            prepared.adapter,
            prepared.samples,
            prepared.encodings,
            forget_ids,
            prepared.anchor_encoding,
            config.evaluation.inference_steps,
            config.evaluation.guidance_scale,
        )
        patched_external = (
            measure_external_scores(
                prepared.adapter,
                prepared.samples,
                prepared.encodings,
                forget,
                scorer,
                config.evaluation.inference_steps,
                config.evaluation.guidance_scale,
            )
            if scorer is not None
            else None
        )
        drift = {
            group: measure_velocity_drift(
                prepared.adapter, prepared.samples, prepared.encodings, capture
            )
            for group, capture in captures.items()
        }
        report.metrics["erasure"] = erasure_summary(
            original_gaps, patched_gaps, "latent_generation_gap_surrogate"
        )
        report.metrics["retention"] = retention_summary(drift)
        if original_external is not None and patched_external is not None:
            external_summary = erasure_summary(
                original_external, patched_external, "external_concept_score", signed=True
            )
            report.metrics["external_erasure"] = external_summary
            report.checks.append(
                CheckResult(
                    name="external_erasure_scorer",
                    status="COMPLETED",
                    metrics=external_summary,
                )
            )
        structure_metrics = _measure_structure(
            prepared.adapter,
            prepared,
            retain_groups,
            structure_hook,
            structure_before,
            config,
        )
        if structure_metrics is not None:
            report.metrics["structure_retention"] = structure_metrics
            report.checks.append(
                CheckResult(
                    name="structure_retention",
                    status="COMPLETED",
                    metrics=structure_metrics,
                )
            )

        if config.resurrection.enabled:
            resurrection = ResurrectionAuditor().audit(
                prepared.adapter,
                artifact,
                prepared.samples,
                prepared.encodings,
                forget,
                prepared.pool.adversarial_paraphrase,
                prepared.anchor_encoding,
                config.resurrection,
                config.evaluation.inference_steps,
                config.evaluation.guidance_scale,
            )
            _merge_resurrection(report, resurrection, destination, config.evaluation.contact_sheets)
    finally:
        if artifact.merged or artifact.attached:
            artifact.unmerge(prepared.adapter)

    report.metrics["selector"] = selection.to_dict()
    report.metrics["sensitivity"] = profile.to_dict()
    report.metrics["run_constants"] = {
        "seed": config.seed,
        "model_id": config.model.model_id,
        "model_revision": config.model.revision,
        "model_family": config.model.family,
        "prompt_set": str(prepared.prompt_path),
        "prompt_sha256": prepared.prompt_sha256,
        "inference_steps": config.evaluation.inference_steps,
        "guidance_scale": config.evaluation.guidance_scale,
        "sensitivity_sigmas": config.sensitivity.timesteps,
        "scorer": config.evaluation.scorer,
        "model_identity": model_identity,
    }
    _finalize_report(destination, config, report)
    return RunResult(destination, report)


def audit_saved_patch(
    config: ExperimentConfig,
    patch_path: str | Path,
    run_dir: Optional[str | Path] = None,
) -> RunResult:
    """Run only post-deployment audits for an existing serializable patch."""
    config.validate()
    source = Path(patch_path)
    artifact = PatchArtifact.load(source)
    prepared = _prepare(config)
    current_identity = _model_identity(config.model, prepared.adapter)
    expected_identity = artifact.metadata.get("model_identity")
    if not isinstance(expected_identity, dict):
        raise ValueError("Patch has no model_identity; refusing a compatibility-unknown audit")
    if expected_identity != current_identity:
        mismatched = sorted(
            key
            for key in set(expected_identity) | set(current_identity)
            if expected_identity.get(key) != current_identity.get(key)
        )
        raise ValueError(f"Patch/model identity mismatch in fields: {mismatched}")
    audit_config = copy.deepcopy(config)
    audit_config.experiment_name = f"{config.experiment_name}_audit"
    audit_config.resurrection.enabled = True
    destination = _run_directory(audit_config, run_dir)
    _write_resolved_config(destination, audit_config, prepared.adapter)
    shutil.copyfile(source, destination / "patch_artifact.safetensors")
    report = EvalReport(
        metrics={
            "audit_only": True,
            "source_patch": str(source),
            "model_identity": current_identity,
        },
        artifacts={"patch_artifact.safetensors": "patch_artifact.safetensors"},
    )
    artifact.merge(prepared.adapter)
    try:
        resurrection = ResurrectionAuditor().audit(
            prepared.adapter,
            artifact,
            prepared.samples,
            prepared.encodings,
            prepared.pool.forget,
            prepared.pool.adversarial_paraphrase,
            prepared.anchor_encoding,
            audit_config.resurrection,
            audit_config.evaluation.inference_steps,
            audit_config.evaluation.guidance_scale,
        )
        _merge_resurrection(
            report,
            resurrection,
            destination,
            audit_config.evaluation.contact_sheets,
        )
    finally:
        if artifact.merged or artifact.attached:
            artifact.unmerge(prepared.adapter)
    _finalize_report(destination, audit_config, report)
    return RunResult(destination, report)


def run_ablation(config: ExperimentConfig, selectors: Sequence[str]) -> List[RunResult]:
    """Vary only ``selector.strategy`` and the run label across otherwise equal configs."""
    if not selectors:
        raise ValueError("At least one selector is required for an ablation")
    if len(selectors) != len(set(selectors)):
        raise ValueError("Ablation selectors must be unique")
    results: List[RunResult] = []
    for selector in selectors:
        variant = copy.deepcopy(config)
        variant.selector.strategy = selector
        variant.experiment_name = f"{config.experiment_name}_{selector}"
        variant.validate()
        results.append(run_experiment(variant))
    comparison_path = None
    if len(results) >= 2:
        comparison_path = compare_runs(
            [result.run_dir for result in results],
            Path(config.output_root) / "selector_ablation_comparison.json",
        )
    manifest = {
        "variable": "selector.strategy",
        "selectors": list(selectors),
        "constant_fields": [
            "model",
            "prompt_set",
            "seed",
            "sensitivity",
            "unlearner",
            "evaluation",
            "resurrection",
        ],
        "runs": [str(result.run_dir) for result in results],
        "comparison": str(comparison_path) if comparison_path is not None else None,
    }
    manifest_path = Path(config.output_root) / "selector_ablation_manifest.json"
    write_json(manifest_path, manifest)
    return results


def compare_runs(run_dirs: Sequence[str | Path], output: str | Path) -> Path:
    """Compare runs only after verifying that selector strategy is the sole config variable."""
    if len(run_dirs) < 2:
        raise ValueError("Compare requires at least two run directories")
    rows: List[Dict[str, object]] = []
    signature: Optional[str] = None
    for raw_dir in run_dirs:
        run_dir = Path(raw_dir)
        metrics = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
        resolved = yaml.safe_load((run_dir / "resolved_config.yaml").read_text(encoding="utf-8"))
        config = resolved["config"]
        current_signature = _ablation_signature(config)
        if signature is None:
            signature = current_signature
        elif current_signature != signature:
            raise ValueError(f"Run {run_dir} changes fields besides selector.strategy")
        selector = config["selector"]["strategy"]
        erasure = metrics["metrics"].get("erasure", {})
        retention = metrics["metrics"].get("retention", {}).get("groups", {})
        resurrection_deltas = {
            check["name"]: check["metrics"]["mean_resurrection_delta"]
            for check in metrics["checks"]
            if check.get("metrics", {}).get("mean_resurrection_delta") is not None
        }
        rows.append(
            {
                "run_dir": str(run_dir),
                "selector": selector,
                "mean_erasure_rate": erasure.get("mean_erasure_rate"),
                "hard_neighbour_drift": retention.get("hard_neighbour_retain", {}).get(
                    "mean_relative_velocity_mse"
                ),
                "unrelated_drift": retention.get("unrelated_retain", {}).get(
                    "mean_relative_velocity_mse"
                ),
                "resurrection_deltas": resurrection_deltas,
            }
        )
    destination = Path(output)
    write_json(destination.with_suffix(".json"), {"variable": "selector.strategy", "runs": rows})
    check_names = sorted({name for row in rows for name in row["resurrection_deltas"]})
    headers = [
        "Selector",
        "Erasure rate",
        "Hard-neighbour drift",
        "Unrelated drift",
        *check_names,
    ]
    lines = [
        "# Selector ablation comparison",
        "",
        "All values come from saved metrics; resurrection checks are not averaged together.",
        "",
        "| " + " | ".join(headers) + " |",
        "|" + "|".join(["---"] + ["---:"] * (len(headers) - 1)) + "|",
    ]
    for row in rows:
        values = [
            str(row["selector"]),
            str(row["mean_erasure_rate"]),
            str(row["hard_neighbour_drift"]),
            str(row["unrelated_drift"]),
            *(str(row["resurrection_deltas"].get(name)) for name in check_names),
        ]
        lines.append("| " + " | ".join(values) + " |")
    destination.with_suffix(".md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return destination.with_suffix(".json")


def _prepare(config: ExperimentConfig) -> PreparedExperiment:
    seed_everything(config.seed, config.deterministic)
    prompt_path = Path(config.prompt_set)
    if not prompt_path.is_absolute():
        prompt_path = Path.cwd() / prompt_path
    prompt_path = prompt_path.resolve()
    pool = PromptPool.from_yaml(prompt_path)
    adapter = build_adapter(config.model)
    items = list(pool.all_prompts())
    batch = adapter.encode_prompts([item.text for item in items]).cpu()
    encodings = {item.id: _slice_encoding(batch, index) for index, item in enumerate(items)}
    anchor = adapter.encode_prompts([config.sensitivity.anchor_prompt]).cpu()
    adapter.release_text_encoders()

    trajectory_items = [
        *pool.forget,
        *pool.hard_neighbour_retain,
        *pool.unrelated_retain,
    ]
    samples: Dict[str, TrajectorySample] = {}
    for item in trajectory_items:
        initial = adapter.initial_noise(item.id, config.seed)
        reference = adapter.generate_latents(
            encodings[item.id],
            initial,
            config.evaluation.inference_steps,
            config.evaluation.guidance_scale,
        )
        samples[item.id] = TrajectorySample(
            prompt_id=item.id,
            x_0=initial.detach().cpu(),
            x_1=reference.detach().cpu(),
        )
    return PreparedExperiment(
        adapter=adapter,
        pool=pool,
        samples=samples,
        encodings=encodings,
        anchor_encoding=anchor,
        prompt_path=prompt_path,
        prompt_sha256=hashlib.sha256(prompt_path.read_bytes()).hexdigest(),
    )


def _slice_encoding(encoding: PromptEncoding, index: int) -> PromptEncoding:
    def slice_tensor(tensor: Optional[torch.Tensor]) -> Optional[torch.Tensor]:
        return tensor[index : index + 1].clone() if tensor is not None else None

    return PromptEncoding(
        embeddings=slice_tensor(encoding.embeddings),
        pooled=slice_tensor(encoding.pooled),
        negative_embeddings=slice_tensor(encoding.negative_embeddings),
        negative_pooled=slice_tensor(encoding.negative_pooled),
    )


def _profile(
    adapter: FlowDiTAdapter,
    prepared: PreparedExperiment,
    config: ExperimentConfig,
    forget_ids: Sequence[str],
) -> SensitivityProfile:
    if config.sensitivity.enabled:
        return SensitivityProfiler().profile(
            adapter,
            prepared.samples,
            prepared.encodings,
            forget_ids,
            prepared.anchor_encoding,
            config.sensitivity,
        )
    return SensitivityProfile(
        block_scores={},
        timestep_scores={},
        selected_blocks=adapter.target_blocks(),
        timestep_window=(0.0, 1.0),
        metadata={"status": "DISABLED", "selected_blocks": "all"},
    )


def _select(
    prepared: PreparedExperiment,
    config: ExperimentConfig,
    profile: SensitivityProfile,
    forget_ids: Sequence[str],
) -> object:
    candidates: List[PromptItem] = []
    for group in config.selector.candidate_groups:
        if group not in {"hard_neighbour_retain", "unrelated_retain"}:
            raise ValueError("Selectors may only choose from retain groups")
        candidates.extend(prepared.pool.group(group))
    context = SelectorContext(
        adapter=prepared.adapter,
        samples=prepared.samples,
        encodings=prepared.encodings,
        anchor_encoding=prepared.anchor_encoding,
        forget_ids=forget_ids,
        timesteps=config.sensitivity.timesteps,
        seed=config.seed,
    )
    return build_selector(config.selector).select(
        candidates,
        config.selector.k,
        context,
        diversity_lambda=config.selector.diversity_lambda,
    )


def _training_sigmas(config: ExperimentConfig, window: Tuple[float, float]) -> List[float]:
    selected = [
        float(sigma)
        for sigma in config.sensitivity.timesteps
        if window[0] <= float(sigma) < window[1] or (window[1] == 1.0 and float(sigma) == 1.0)
    ]
    if selected:
        return selected
    return [(window[0] + window[1]) / 2.0]


def _structure_hook(config: ExperimentConfig) -> Tuple[Optional[object], Optional[CheckResult]]:
    factory = config.evaluation.structure_hook
    if not factory:
        return None, None
    try:
        if factory == "lpips":
            return LpipsStructureScorer(config.model.device), None
        hook = load_structure_hook(factory)
        if isinstance(hook, type):
            hook = hook()
        return hook, None
    except ImportError as error:
        return None, CheckResult(name="structure_retention", status="SKIPPED", reason=str(error))


def _capture_structure_images(
    adapter: FlowDiTAdapter,
    prepared: PreparedExperiment,
    groups: Mapping[str, Sequence[PromptItem]],
    hook: Optional[object],
) -> Dict[str, object]:
    if hook is None:
        return {}
    images: Dict[str, object] = {}
    for prompts in groups.values():
        for prompt in prompts:
            decoded = adapter.decode_latents(prepared.samples[prompt.id].x_1)
            if len(decoded) != 1:
                raise ValueError("Structure scoring requires one image per prompt")
            images[prompt.id] = decoded[0]
    return images


def _measure_structure(
    adapter: FlowDiTAdapter,
    prepared: PreparedExperiment,
    groups: Mapping[str, Sequence[PromptItem]],
    hook: Optional[object],
    before: Mapping[str, object],
    config: ExperimentConfig,
) -> Optional[Dict[str, object]]:
    if hook is None:
        return None
    if not before:
        return None
    per_prompt: Dict[str, float] = {}
    for prompts in groups.values():
        for prompt in prompts:
            latents = adapter.generate_latents(
                prepared.encodings[prompt.id],
                prepared.samples[prompt.id].x_0,
                config.evaluation.inference_steps,
                config.evaluation.guidance_scale,
            )
            after = adapter.decode_latents(latents)[0]
            compare = getattr(hook, "compare", hook)
            per_prompt[prompt.id] = float(compare(before[prompt.id], after))
    return {
        "metric": "configured_structure_hook_distance",
        "mean_distance": sum(per_prompt.values()) / len(per_prompt),
        "per_prompt": per_prompt,
    }


def _merge_resurrection(
    report: EvalReport,
    resurrection: ResurrectionResult,
    destination: Path,
    contact_sheets: bool,
) -> None:
    report.checks.extend(resurrection.checks)
    if contact_sheets:
        report.artifacts.update(write_image_comparisons(destination, resurrection.images))


def _run_directory(config: ExperimentConfig, run_dir: Optional[str | Path]) -> Path:
    if run_dir is not None:
        destination = Path(run_dir)
    else:
        timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
        destination = Path(config.output_root) / f"{timestamp}_{config.experiment_name}"
    destination.mkdir(parents=True, exist_ok=False)
    return destination


def _write_resolved_config(
    destination: Path, config: ExperimentConfig, adapter: FlowDiTAdapter
) -> None:
    write_yaml(
        destination / "resolved_config.yaml",
        {"config": config.to_dict(), "environment": _environment(adapter, config)},
    )


def _model_identity(config: ModelConfig, adapter: FlowDiTAdapter) -> Dict[str, object]:
    """Hash every transformer state tensor for saved-patch compatibility checks."""
    digest = hashlib.sha256()
    for name, tensor in sorted(adapter.transformer.state_dict().items()):
        if not isinstance(tensor, torch.Tensor):
            raise TypeError(f"Non-tensor transformer state is unsupported: {name}")
        value = tensor.detach().cpu().contiguous()
        digest.update(name.encode("utf-8"))
        digest.update(str(value.dtype).encode("utf-8"))
        digest.update(str(tuple(value.shape)).encode("utf-8"))
        digest.update(value.view(torch.uint8).numpy().tobytes())
    return {
        "family": config.family,
        "model_id": config.model_id,
        "revision": config.revision,
        "dtype": config.dtype,
        "transformer_sha256": digest.hexdigest(),
    }


def _environment(adapter: FlowDiTAdapter, config: ExperimentConfig) -> Dict[str, object]:
    package_dir = Path(__file__).resolve().parent
    try:
        commit = subprocess.run(
            ["git", "-C", str(package_dir), "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
        dirty = bool(
            subprocess.run(
                ["git", "-C", str(package_dir), "status", "--porcelain"],
                check=True,
                capture_output=True,
                text=True,
            ).stdout.strip()
        )
    except (OSError, subprocess.CalledProcessError):
        commit, dirty = "UNAVAILABLE", None
    try:
        diffusers_version = importlib.metadata.version("diffusers")
    except importlib.metadata.PackageNotFoundError:
        diffusers_version = "NOT_INSTALLED"
    hardware: Dict[str, object] = {
        "configured_device": config.model.device,
        "cuda_available": torch.cuda.is_available(),
        "mps_available": torch.backends.mps.is_available(),
    }
    if config.model.device.startswith("cuda") and torch.cuda.is_available():
        hardware["cuda_device_name"] = torch.cuda.get_device_name(config.model.device)
    return {
        "git_commit": commit,
        "git_dirty": dirty,
        "python": sys.version,
        "platform": platform.platform(),
        "torch": str(torch.__version__),
        "erasus": __version__,
        "diffusers": diffusers_version,
        "hardware": hardware,
        "scheduler": adapter.scheduler_metadata(),
    }


def _finalize_report(destination: Path, config: ExperimentConfig, report: EvalReport) -> None:
    report.artifacts.update(
        {
            "resolved_config.yaml": "resolved_config.yaml",
            "metrics.json": "metrics.json",
            "summary.md": "summary.md",
        }
    )
    if (destination / "coreset_indices.json").exists():
        report.artifacts["coreset_indices.json"] = "coreset_indices.json"
    if (destination / "sensitivity.json").exists():
        report.artifacts["sensitivity.json"] = "sensitivity.json"
    if (destination / "patch_artifact.safetensors").exists():
        report.artifacts["patch_artifact.safetensors"] = "patch_artifact.safetensors"
    write_json(destination / "metrics.json", report.to_dict())
    write_summary(
        destination / "summary.md",
        report,
        config.experiment_name,
        config.selector.strategy,
        config.unlearner.strategy,
    )


def _ablation_signature(config: Mapping[str, object]) -> str:
    copied = copy.deepcopy(dict(config))
    copied.pop("experiment_name", None)
    selector = copied.get("selector", {})
    if isinstance(selector, dict):
        selector.pop("strategy", None)
    return json.dumps(copied, sort_keys=True)

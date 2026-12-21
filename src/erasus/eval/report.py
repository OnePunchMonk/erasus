"""Deterministic JSON, Markdown, YAML, and image-contact-sheet artifacts."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Mapping, Sequence

import yaml
from PIL import Image, ImageDraw

from erasus.core.types import EvalReport


def write_json(path: str | Path, payload: Mapping[str, object]) -> None:
    """Write strict, sorted JSON without NaN or Infinity values."""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n"
    destination.write_text(text, encoding="utf-8")


def write_yaml(path: str | Path, payload: Mapping[str, object]) -> None:
    """Write sorted, human-auditable YAML."""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        yaml.safe_dump(dict(payload), sort_keys=True, allow_unicode=True),
        encoding="utf-8",
    )


def write_summary(
    path: str | Path,
    report: EvalReport,
    experiment_name: str,
    selector: str,
    unlearner: str,
) -> None:
    """Write a concise human-readable report, including every skipped reason."""
    lines = [
        f"# Erasus run: {experiment_name}",
        "",
        f"- Selector: `{selector}`",
        f"- Unlearner: `{unlearner}`",
        "- Metric caveat: latent/velocity gaps are surrogates unless an external scorer is named.",
        "",
        "## Metrics",
        "",
        "```json",
        json.dumps(report.metrics, indent=2, sort_keys=True, allow_nan=False),
        "```",
        "",
        "## Audit checks",
        "",
        "| Check | Status | Reason |",
        "|---|---|---|",
    ]
    for check in report.checks:
        reason = (check.reason or "").replace("|", "\\|")
        lines.append(f"| {check.name} | {check.status} | {reason} |")
    lines.extend(["", "## Artifacts", ""])
    for name, artifact in sorted(report.artifacts.items()):
        lines.append(f"- `{name}`: `{artifact}`")
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_contact_sheet(
    path: str | Path,
    before: Sequence[object],
    after: Sequence[object],
    title: str,
    thumbnail: int = 256,
) -> bool:
    """Write a paired PIL-image sheet; return ``False`` for non-image/toy outputs."""
    if not before or not after:
        return False
    if not all(isinstance(image, Image.Image) for image in [*before, *after]):
        return False
    if len(before) != len(after):
        raise ValueError("Before/after contact-sheet image counts must match")
    label_height = 24
    sheet = Image.new(
        "RGB",
        (thumbnail * 2, (thumbnail + label_height) * len(before) + label_height),
        "white",
    )
    draw = ImageDraw.Draw(sheet)
    draw.text((4, 4), title, fill="black")
    for index, (old, new) in enumerate(zip(before, after)):
        top = label_height + index * (thumbnail + label_height)
        old_image = old.convert("RGB")
        new_image = new.convert("RGB")
        old_image.thumbnail((thumbnail, thumbnail))
        new_image.thumbnail((thumbnail, thumbnail))
        sheet.paste(old_image, (0, top + label_height))
        sheet.paste(new_image, (thumbnail, top + label_height))
        draw.text((4, top + 4), f"{index}: before", fill="black")
        draw.text((thumbnail + 4, top + 4), f"{index}: after/transformed", fill="black")
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(destination)
    return True


def write_image_comparisons(
    run_dir: str | Path, images: Mapping[str, List[object]]
) -> Dict[str, str]:
    """Write before/after and any available post-quantization contact sheets."""
    artifacts: Dict[str, str] = {}
    before = images.get("before", [])
    after = images.get("after", [])
    comparisons = {"after": after}
    comparisons.update(
        (name, values) for name, values in images.items() if name.startswith("post_quant_")
    )
    for name, transformed in comparisons.items():
        filename = f"contact_sheet_{name}.png"
        if write_contact_sheet(
            Path(run_dir) / filename, before, transformed, f"Erasus: before vs {name}"
        ):
            artifacts[filename] = filename
    return artifacts

"""Minimal ``erasus run``, ``erasus audit``, and ``erasus compare`` CLI."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Optional, Sequence

from erasus.core.config import ExperimentConfig
from erasus.runner import audit_saved_patch, compare_runs, run_ablation, run_experiment


def build_parser() -> argparse.ArgumentParser:
    """Build the deliberately small command-line interface."""
    parser = argparse.ArgumentParser(prog="erasus")
    subparsers = parser.add_subparsers(dest="command", required=True)

    run = subparsers.add_parser("run", help="Run an experiment or selector ablation")
    run.add_argument("--config", required=True, help="Typed experiment YAML")
    run.add_argument(
        "--ablate-selectors",
        help="Comma-separated random,clip_diverse,boundary_velocity sweep",
    )

    audit = subparsers.add_parser("audit", help="Audit an existing patch artifact")
    audit.add_argument("--patch", required=True, help="Path to patch_artifact.safetensors")
    audit.add_argument(
        "--config",
        help="Experiment YAML; defaults to resolved_config.yaml beside the patch",
    )

    compare = subparsers.add_parser("compare", help="Compare single-variable ablation runs")
    compare.add_argument("runs", nargs="+", help="Run directories containing metrics.json")
    compare.add_argument("--output", required=True, help="Output JSON/Markdown basename")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Execute one CLI command and print only artifact locations."""
    args = build_parser().parse_args(argv)
    if args.command == "run":
        config = ExperimentConfig.from_yaml(args.config)
        if args.ablate_selectors:
            selectors = [
                value.strip() for value in args.ablate_selectors.split(",") if value.strip()
            ]
            results = run_ablation(config, selectors)
        else:
            results = [run_experiment(config)]
        for result in results:
            print(result.run_dir)
        return 0
    if args.command == "audit":
        patch = Path(args.patch)
        config_path = args.config or patch.parent / "resolved_config.yaml"
        config = ExperimentConfig.from_yaml(config_path)
        result = audit_saved_patch(config, patch)
        print(result.run_dir)
        return 0
    if args.command == "compare":
        output = compare_runs(args.runs, args.output)
        print(output)
        return 0
    raise ValueError(f"Unknown command: {args.command}")


if __name__ == "__main__":
    raise SystemExit(main())

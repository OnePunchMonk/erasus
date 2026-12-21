"""Run a strict single-variable selector ablation from the repository root."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from erasus.core.config import ExperimentConfig
from erasus.runner import run_ablation


def main() -> int:
    """Run selectors while holding model, data, seeds, latents, and scorers constant."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument(
        "--selectors",
        default="random,clip_diverse,boundary_velocity",
        help="Comma-separated selector strategies",
    )
    args = parser.parse_args()
    config = ExperimentConfig.from_yaml(args.config)
    selectors = [value.strip() for value in args.selectors.split(",") if value.strip()]
    results = run_ablation(config, selectors)
    for result in results:
        print(result.run_dir)
    manifest = Path(config.output_root) / "selector_ablation_manifest.json"
    print(manifest)
    return 0


if __name__ == "__main__":
    sys.exit(main())

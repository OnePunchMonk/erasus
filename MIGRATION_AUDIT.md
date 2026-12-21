# Migration Audit — Flow-Matching DiT Pivot

## Baseline

- Audited `main` at commit `da189c2` before creating `refactor/dit-unlearning-v0.3`.
- The old tree contained 543 tracked files, including 388 Python files.
- The package used a flat `erasus/` root, decorator registries, and broad model/strategy APIs.
- No rectified-flow, flow-matching, MMDiT, or DiT implementation existed. The diffusion code targeted DDPM-style UNet noise prediction, so its math could not be reused safely.

## What existed

- `erasus/core/`: selector/strategy/unlearner base classes, registries, configuration, coreset containers, and training pipelines.
- `erasus/selectors/`: random, geometry-based, gradient-based, learning-based, and ensemble selectors.
- `erasus/models/`: CLIP/VLM, LLM, audio, video, and legacy Stable Diffusion wrappers.
- `erasus/strategies/`: generic, LLM, VLM, parameter, data, inference-time, and UNet diffusion methods.
- `erasus/metrics/`, `evaluation/`, `privacy/`, `certification/`, `visualization/`, `service/`, `integrations/`, and `benchmarks/`: broad evaluation and serving surfaces.
- Top-level apps, Hydra configs, Sphinx docs, notebooks, examples, papers, dashboards, and tracked build/extraction artifacts.

## Salvaged concepts (reimplemented, not imported)

| Old source | Salvaged idea | Required change |
|---|---|---|
| `erasus/selectors/random_selector.py` | Seeded uniform baseline | Use stable prompt IDs and an explicit local RNG; select retain candidates, not forget samples. |
| `erasus/selectors/geometry_based/kcenter.py` | Greedy farthest-point/k-center coverage | Reimplement deterministically over cached prompt embeddings with unique-index and budget checks. |
| `erasus/selectors/quality_metrics.py` | Coverage/diversity audit ideas | Keep only small, tested embedding-distance calculations needed by the new selectors. |
| `erasus/selectors/gradient_based/gradient_norm.py` | Per-sample gradient-norm scoring | Re-derive for flow-matching velocity loss and per-DiT-block profiling. |
| `erasus/models/diffusion/diffusion_utils.py` | Timestep sampling and importance-profiling concept | Discard beta/SNR/DDPM equations; use the wrapped flow scheduler's sigma convention and velocity target. |
| `erasus/strategies/diffusion_specific/timestep_masking.py` | Restrict edits to sensitive timesteps | Replace UNet cross-entropy/noise logic with flow velocity losses and explicit sigma windows. |
| `tests/conftest.py`, `tests/unit/test_selectors.py` | Tiny-model fixtures and selector budget/determinism test pattern | Replace classifiers/data loaders with a CPU Flow-Matching toy DiT and prompt trajectory fixtures. |
| `.github/workflows/ci.yml`, `pyproject.toml` | CI/package skeleton | Retain lint/test/build ideas; remove old paths, dependency bloat, and inconsistent coverage gates. |

The old registry, public-API semver contract, classification data-loaders, and DDPM equations are intentionally **not** salvaged. The new design favors flat interfaces and explicit config-driven construction.

## Deleted and why

- **CLIP/VLM, LLM/TOFU, audio, video, classification, and generic multimodal unlearning:** outside the focused Flow-Matching DiT thesis.
- **Legacy SD1.x/DALLE/Imagen scripts and UNet cross-attention surgery:** wrong architecture and noise-prediction parameterization for modern MMDiTs.
- **Privacy, Certification, Visualization, dashboard, service, and generic tracking APIs:** abstraction and serving bloat unrelated to the new audit deliverable.
- **Learning-based/ensemble selector stacks and duplicate aliases:** unnecessary training loops, registries, and maintenance surface; only random, embedding-diverse, and boundary-velocity selectors remain.
- **Old benchmarks, notebooks, docs, examples, Hydra configs, and roadmap:** contained stale APIs and non-DiT claims.
- **Tracked `dist/`, `erasus.egg-info/`, and `temp_extracted/`:** generated or extracted artifacts, not source.
- **Old tests and public-API contracts:** tested deleted modalities and registries; replaced by CPU end-to-end DiT tests.

## Migration guarantees

- Work began on `refactor/dit-unlearning-v0.3` from a clean `main`. A final fast-forward to `main` is performed only after verification, following the user's later explicit push instruction.
- Model IDs, dtypes, devices, block names, and scheduler settings are config-driven.
- No benchmark result is carried over from the old broad benchmark suite; all new result cells remain explicitly marked `TBD` until the new ablation is run.
- Optional quantization/scorer dependencies produce explicit `SKIPPED` checks with reasons rather than silent dtype or backend substitution.

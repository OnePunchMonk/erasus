# Erasus

Erasus is a focused research library for concept unlearning in **flow-matching Diffusion Transformers (DiTs/MMDiTs)**. It combines boundary-aware retain coresets, block/timestep-scoped mergeable patches, and post-deployment **concept-resurrection audits** for quantization, guidance, sampler-step, and paraphrase changes.

## Thesis

Legacy UNet erasure methods do not directly transfer to joint-attention MMDiTs or rectified-flow velocity objectives. Erasus therefore tests three specific ideas:

1. **Boundary-aware retain coresets:** select hard neighbours using actual forget/retain velocity divergence plus an explicit embedding-diversity term, rather than relying only on random retention.
2. **Surgical scoping:** profile forget-suppression gradient influence by transformer block and sigma window, then train only configured low-rank projections.
3. **Deployment robustness:** measure whether concept separation returns after real deployment transforms instead of assuming that one erased checkpoint stays erased.

The canonical trajectory convention is `x_0 = noise`, `x_1 = clean`, `sigma = 0` for clean data, and `sigma = 1` for noise:

```text
x_sigma = (1 - sigma) * x_1 + sigma * x_0
velocity target = dx/dsigma = x_0 - x_1
```

The toy adapter implements this equation directly. The Diffusers adapter uses the wrapped flow scheduler's `scale_noise` and timestep/sigma metadata; it does not use DDPM beta or epsilon-prediction equations.

## Architecture

```text
src/erasus/
├── cli.py                     # erasus run / audit / compare
├── runner.py                  # Reproducible experiment and ablation harness
├── core/                      # Strict configs, shared types, seeds and fixed x_0
├── models/
│   ├── base.py                # FlowDiTAdapter protocol and flow equations
│   ├── diffusers_flow.py      # Config-driven FLUX / SD3 adapter + embedding cache
│   └── toy_dit.py             # Explicit-attention two-block CPU DiT
├── selectors/                 # random, clip_diverse, boundary_velocity, sensitivity
├── unlearners/                # surgical_lora, flow_esd, closed_form, patch artifacts
└── eval/                      # erasure, retention, resurrection, reports
```

Every run writes `resolved_config.yaml`, `coreset_indices.json`, `sensitivity.json`, `patch_artifact.safetensors`, `metrics.json`, and `summary.md`. Patch metadata includes model ID/revision/dtype and a SHA-256 hash of every transformer state tensor; saved audits refuse incompatible checkpoints or changed weights. Real decoded outputs also produce before/after and available post-quantization contact sheets when `evaluation.contact_sheets: true`.

Visual HLD/LLD, platform structure, model/method plugin guides, and the resurrection-audit flow are indexed in [`docs/README.md`](docs/README.md).

## Quickstart: CPU end-to-end test

Run from the repository root:

```bash
python3 -m pip install -e '.[dev]'
pytest -q
ruff check .
erasus run --config configs/toy_e2e.yaml
```

The toy configuration executes sensitivity profiling, all major pipeline stages, surgical LoRA training, merge/unmerge, resurrection sweeps, and report serialization without downloading a checkpoint. The test suite also exercises all three selectors and the CLI.

## Real single-variable selector ablation + resurrection audit

The supplied real config uses `stabilityai/stable-diffusion-3.5-medium`; model ID, revision, dtype, device, block patterns, and projection names are all config-driven. Authenticate with Hugging Face and accept the model license first if required.

```bash
python3 -m pip install -e '.[dev,quant]'
erasus run --config configs/ablation_selector_dit.yaml \
  --ablate-selectors random,clip_diverse,boundary_velocity
```

This varies only `selector.strategy` and the run label. Backbone, prompt file, seed, initial noises, reference trajectories, sensitivity settings, unlearner, sampler, scorer, and resurrection settings remain constant. It writes a manifest and `selector_ablation_comparison.{json,md}` under `runs/`; CFG, step-count, paraphrase, and quantization deltas stay in separate columns rather than being averaged into an arbitrary composite.

To audit a saved patch again without retraining:

```bash
erasus audit --patch runs/<run_dir>/patch_artifact.safetensors
```

The audit command reads `resolved_config.yaml` beside the patch by default and verifies the patch's transformer weight hash before merging. Set `resurrection.quantization_backend` to `torchao`, `bitsandbytes`, or `auto`, and configure `fp8`, `int8`, or `int4` modes in YAML. Guidance scales must be `>=1` so direct velocity prediction and pipeline sampling share CFG semantics. `resurrection.paraphrases: false` explicitly skips that sweep. A missing or unsupported backend is reported as `SKIPPED` with its exact reason; it is never reported as a successful BF16 substitution. Bitsandbytes requires CUDA and does not provide the FP8 check. Quantization scope is the transformer only; VAE and text encoders remain unchanged.

## Metrics and external scorers

Default erasure/retention/resurrection metrics are **latent/velocity geometry surrogates**:

- Erasure compares patched versus original forget/anchor generation gaps.
- Retention measures relative velocity drift separately on hard-neighbour and unrelated prompts.
- Resurrection reports `patched_gap / original_gap` under the same transform and its delta from the default ratio. Positive delta means more concept separation recovered; there is no universal pass threshold.

For image-level evaluation, configure `evaluation.scorer: clip` with `evaluation.scorer_model_id`, or use `evaluation.scorer: external` with `evaluation.scorer_factory: module:attribute`. The factory must return an object implementing `score(images, prompts)`. Optional structure comparison supports `evaluation.structure_hook: lpips` or a custom `module:attribute` hook. Missing optional dependencies produce explicit check statuses.

## Benchmark results

No real-model benchmark has been run for this refactor. Every cell below is intentionally unresolved:

| Selector | Forget erasure | Hard-neighbour drift | Unrelated drift | CFG resurrection | Step-count resurrection | Paraphrase resurrection | INT8 resurrection |
|---|---|---|---|---|---|---|---|
| random | TBD — run ablation command | TBD | TBD | TBD | TBD | TBD | TBD |
| clip_diverse | TBD — run ablation command | TBD | TBD | TBD | TBD | TBD | TBD |
| boundary_velocity | TBD — run ablation command | TBD | TBD | TBD | TBD | TBD | TBD |

## Constraints & limitations

- **Real checkpoints are not yet validated.** Checkpoint-free tests cover the installed flow scheduler, FLUX packing contract, nested-block discovery, and cache behavior, but FLUX/SD3 encoding, transformer execution, scheduler shifting, and decoding still need a real-checkpoint smoke test before research use.
- **Toy results are pipeline tests, not semantic evidence.** The small synthetic prompt split and geometry metrics do not prove visual concept removal, layout preservation, or object-count retention.
- **Reference latents are self-generated by the original model** from fixed initial noise. They are controlled behavior references, not ground-truth image/latent datasets.
- **No VRAM or speed claim is validated.** Cached CPU prompt embeddings, released text encoders, BF16 configuration, and gradient checkpointing are provided, but the real config has not been measured on a 24 GB GPU or Apple Silicon.
- **Scheduler shift can differ between direct velocity profiling and pipeline generation.** Review `scheduler` metadata in each resolved config when interpreting sigma-window results.
- **Quantization is backend/version dependent.** The audit uses a host-memory transformer deep copy for module restoration while preserving mixed tensor dtypes, which can require substantial RAM. Failures are marked `FAILED`; unavailable backends are `SKIPPED`.
- **Prompt caches are provenance-keyed.** Disk embeddings vary by model/revision/family/dtype, prompt list, sequence length, and erasus/diffusers versions. Strict deterministic algorithms can reject unsupported operations; such errors are surfaced rather than silently disabling determinism.
- **Closed-form edits and activation capture can be memory-intensive.** They are optional baselines, not the default scalable path.

See `MIGRATION_AUDIT.md` for what was deleted, which concepts were reimplemented, and why the old universal multimodal APIs were removed.

# Erasus architecture diagrams

These diagrams document the current Flow-Matching DiT unlearning architecture, its extension contracts, and its reproducible audit flow. Each PNG has a matching editable Excalidraw source under [`excalidraw/`](excalidraw/). The PNGs are rendered at 2400 px width; after editing a source, re-export its paired PNG so the two stay synchronized.

## Diagram index

| # | Diagram | PNG | Editable source | What it covers |
|---|---|---|---|---|
| 01 | High-level architecture | [01-hld.png](01-hld.png) | [01-hld.excalidraw](excalidraw/01-hld.excalidraw) | CLI commands, runner orchestration, model adapters, selectors, unlearners, evaluation, run artifacts, full-run vs saved-audit vs compare paths. |
| 02 | Low-level execution sequence | [02-lld.png](02-lld.png) | [02-lld.excalidraw](excalidraw/02-lld.excalidraw) | Fixed noise/reference creation, flow equations, sensitivity profiling, coreset selection, block/timestep targeting, low-rank training, merge parity, evaluation, and unmerge. |
| 03 | Platform and artifact structure | [03-platform.png](03-platform.png) | [03-platform.excalidraw](excalidraw/03-platform.excalidraw) | Package layout, configuration and dependency boundaries, runtime/device support, reproducible run directories, and test/build evidence. |
| 04 | Plug in a model | [04-model-plugin.png](04-model-plugin.png) | [04-model-plugin.excalidraw](excalidraw/04-model-plugin.excalidraw) | `FlowDiTAdapter` methods and tensor contracts, Diffusers/toy implementations, prompt-embedding cache, target-block discovery, patch/merge hooks, and adapter tests. |
| 05 | Plug in methods: protocols | [05-method-plugin.png](05-method-plugin.png) | [05-method-plugin.excalidraw](excalidraw/05-method-plugin.excalidraw) | `CoresetSelector` and `BaseUnlearner` protocols, their context objects, return types, shared helpers, and the requirement to return with the adapter unpatched. |
| 06 | Plug in methods: wiring and proof | [06-method-wiring.png](06-method-wiring.png) | [06-method-wiring.excalidraw](excalidraw/06-method-wiring.excalidraw) | Explicit builder/config registration, selector and unlearner test checklists, low-rank vs dense patch formats, merge/unmerge proof, and single-variable ablation constants. |
| 07 | Resurrection audit | [07-resurrection.png](07-resurrection.png) | [07-resurrection.excalidraw](excalidraw/07-resurrection.excalidraw) | Saved-patch identity gate, paired original/patched sweeps, gap-ratio math, CFG/step/paraphrase/quantization checks, explicit statuses, quantization restoration, and reports. |

## Full run vs saved audit vs comparison

- **Full run — `erasus run`:** executes preparation, sensitivity profiling, selection, unlearning, evaluation, and optionally resurrection auditing. Depending on the configuration, its run directory contains `resolved_config.yaml`, `sensitivity.json`, `coreset_indices.json`, `patch_artifact.safetensors`, `metrics.json`, `summary.md`, and image contact sheets.
- **Saved audit — `erasus audit`:** loads an existing patch and its resolved configuration, then refuses the audit unless model family, model ID, revision, dtype, and the rolling `transformer_sha256` match. It writes a new audit directory containing the resolved audit config, a copy of the source patch, `metrics.json`, `summary.md`, and optional contact sheets. It does **not** recreate coreset/sensitivity artifacts or imply that retraining occurred.
- **Comparison — `erasus compare`:** reads saved run metrics and enforces the ablation signature: only `selector.strategy` and the experiment/run label may differ. It writes separate JSON and Markdown comparisons; resurrection checks remain separate rather than being averaged into an unsupported composite score.

## Editing

Open any file in [`excalidraw/`](excalidraw/) with Excalidraw, make the change, and export the corresponding PNG into this directory. The diagrams describe implemented interfaces and controls; they do not contain invented benchmark results or claims of real-checkpoint validation.

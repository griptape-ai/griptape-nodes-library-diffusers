# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## About This Repository

This is the **Diffusion Library** — a Griptape Nodes library that exposes 🧨 Diffusers pipelines as composable nodes (Build Pipeline, VAE encode/decode, noise, denoise, latent math, ControlNet, LoRA, etc.). Each diffusion stage is its own node, so flows can branch, chain, and reorder steps (multi-stage refinement, ControlNet stacking, latent composition, first/last-frame video conditioning, latent upscaling).

It is consumed by the [`griptape-nodes`](../griptape-nodes) engine, which loads it via `griptape-nodes-library.json`.

## Development

**Commands**

All development is uv-backed. Run these directly from the repo root:

```bash
uv sync --all-groups                         # install deps (edit-time only, on purpose)
make check                                   # everything CI runs
make fix                                     # auto-fix format and lint
make test/unit                               # unit tests (excludes tests/workflows)
```

`make check` runs `ruff format --check`, `ruff check`, `pyright .` (against the execution venv), JSON validation, the worker-safety and edit-time-import gates, the changelog check, and both test suites (`test/unit`, `test/exec`). Underlying ruff commands: `uv run ruff format --check` / `uv run ruff check .`.

**Iteration Loop**

1. **Make the change**: implement the feature or fix.
2. **Run checks**: `make check` to surface lint, format, and type issues.
3. **Fix issues**: resolve everything from the previous step (`make fix` handles autofixable ones).
4. **Run tests**: `make test/unit` once checks pass.
5. **Continue working**: move on to the next change.

## Working Principles

Adapted from the [Karpathy CLAUDE.md guidelines](https://github.com/multica-ai/andrej-karpathy-skills/blob/main/CLAUDE.md). The full text there has the rationale; the rules below are the ones we enforce in this repo.

**Think before coding.** State assumptions explicitly. If a request is ambiguous, name the interpretations and ask — do not pick silently. If a simpler approach exists than what was asked for, say so before implementing. If you are confused, stop and name what's unclear.

**Simplicity first.** Write the minimum code that solves the problem. No speculative features, configurability, abstractions for single-use code, or error handling for impossible scenarios. If 200 lines could be 50, rewrite it. (This generalizes the Exception Handling rules below.)

**Surgical changes.** Every changed line should trace directly to the user's request.

- Do not "improve" adjacent code, comments, or formatting.
- Do not refactor things that aren't broken.
- Match the existing style of the file you're editing, even if you'd do it differently elsewhere.
- Remove imports/variables/functions that *your* changes orphaned. Do not delete pre-existing dead code unless asked — mention it instead.

**Goal-driven execution.** For multi-step work, state a brief plan with per-step verification before starting:

```
1. <step> → verify: <check>
2. <step> → verify: <check>
```

Prefer verifiable goals ("write a failing test for X, then make it pass") over imperative ones ("add validation for X").

## Code Style Preferences

**Avoid Tuples For Return Values** — Tuples should be a last resort. When unavoidable, use `NamedTuple` for clarity. Prefer separate variables, dataclasses, or other named structures.

**Simple, Readable Logic Flow** — Prefer simple, easy-to-follow logic over complex nested expressions:

- Use explicit if/else instead of ternaries or nested conditionals
- Break complex nested expressions into clear, separate statements
- Bad: `value = func() if condition else None`
- Good:
    ```python
    if condition:
        value = func()
    else:
        value = None
    ```

**CRITICAL: Evaluate ALL failure cases first, success path ONLY at the end** — MANDATORY unless explicitly asked otherwise:

- All validation checks, error conditions, and failure cases go at the top of the function
- Each failure case exits immediately (return/raise) with a clear error message
- The success path is at the absolute bottom — never return in the middle
- Multiple returns in the success path usually means you're doing it wrong (unless explicitly requested)
- Bad:
    ```python
    def process_data(value):
        if value > 0:
            result = calculate(value)
            return result  # SUCCESS IN MIDDLE
        return "Error: value must be positive"
    ```
- Good:
    ```python
    def process_data(value):
        if value <= 0:
            return "Error: value must be positive"
        if value > 1000:
            return "Error: value too large"

        result = calculate(value)
        return result
    ```

**Keep heavy dependencies out of import time** — imports at the top of the file, with one systematic exception:

- Light imports (stdlib, `griptape_nodes`, `griptape`, this library's own modules) go at the top of the file, standard order.
- **Heavy dependencies must not be imported at module scope.** `torch`, `diffusers`, `transformers`, `accelerate`, `numpy`, `PIL`, `cv2`, `safetensors`, `peft`, `scipy`, `Imath`/`OpenEXR` and friends are declared in `pip_dependencies_exec`, not `pip_dependencies`, so they exist only in a worker's execution venv. The orchestrator imports every module under `nodes/` to build the node classes, and it does so without them installed.
- Three ways to defer, in order of preference:
    1. Annotation-only use → a `TYPE_CHECKING` block. The file needs `from __future__ import annotations`.
    2. A module-scope type alias → `type Alias = ...` (PEP 695), whose right-hand side is evaluated lazily.
    3. Runtime use → `import` inside the function that uses it.
- A decorator is evaluated while the class body runs, so `@torch.no_grad()` imports torch at import time. Use `no_grad` / `inference_mode` from [`utils/torch_utils.py`](modular_diffusion_nodes_library/utils/torch_utils.py) instead.
- Validation that needs a real pipeline class belongs in `tests/`, not in a module-scope guard. See [tests/test_pipeline_type_override_coverage.py](tests/test_pipeline_type_override_coverage.py).
- **A node's `__init__` must not reach a pipeline class either.** Deferring an import only helps if nothing calls it at edit time, and the orchestrator constructs every node class to show it in the editor. Anything derived from a pipeline's `__init__` signature is a fact about the pinned diffusers: declare it per pipeline type and pin it with a test. `_component_slots` on [`modular_pipeline_type_parameters.py`](modular_diffusion_nodes_library/parameters/modular_pipeline_type_parameters.py) plus [tests/test_component_slots.py](tests/test_component_slots.py) is the precedent.
- Circular imports remain the other reason to import inside a function. When that is the reason, say so in a comment naming the cycle.

**Two environments, on purpose.** `uv sync` installs only the edit-time set, because the engine splices that environment onto the orchestrator's `sys.path` — so a dev orchestrator behaves like a real one and a heavy package reaching it fails here too. The execution set is the `exec` extra; `make test/exec` builds a separate `.venv-test-exec` for the tests that read real diffusers or torch objects. Never add a heavy package to `[project] dependencies`: `scripts/sync_dependencies.py` refuses, and `.venv` is what the orchestrator gets.

`uv run python scripts/check_edit_time_imports.py` is the gate: it imports every node module **and constructs every node class**, then fails if a heavy package was reached. Run it after touching imports or a node's `__init__`. It is worth running in both environments — on `.venv` a reach fails the way a real orchestrator would, and on the exec venv `sys.modules` catches a reach that would otherwise succeed silently. It does not wire a pipeline into a node, so validation and dynamic-parameter code is outside its reach.

## Running in a worker

A library whose nodes execute in a worker runs in two processes, and node code has to be written for
both. Two rules, each with a gate:

**Do not reach for an engine manager.** `GriptapeNodes.<Manager>()` raises during node execution in a
worker: that process holds its own copy of the state, so an answer served locally would be silently
wrong. Use `GriptapeNodes.handle_request(...)`, which routes to whichever process owns the state — the
engine's error message names the request for each manager. `utils/config_utils.py` wraps the two config
reads this library needs. A manager *construction*-time read is fine, because a worker builds its
transient node before the guarded scope opens. `make check/worker-safe` fails on the rest.

**Do not read a `serializable=False` parameter outside the process that produced it.** Those values are
held where they were built and travel as a reference, so reading one elsewhere raises — including just
checking whether it is set. Anything that inspects a latent, a loaded model, or a driver class belongs
in `validate_in_execution_environment`, which runs where the node runs. `validate_before_node_run` keeps
what the orchestrator can answer: declarations, plain values, graph shape. A worker's node is transient
and has no connections, so a question about the graph is answerable *only* on the orchestrator.

## Exception Handling

**CRITICAL: Only wrap code that actually raises exceptions** — Never add try/except speculatively:

- Verify the code actually raises (docs, source, type hints) before adding handling
- Do not add try/except "just in case"
- If unsure, ASK

**Use specific, narrow exception blocks** — Broad handling makes debugging impossible:

- Catch only the specific exception types that can be raised (e.g. `FileNotFoundError`, not `Exception`)
- Keep try blocks as small as possible — wrap only the exact lines that raise
- Each distinct failing operation gets its own try/except with a specific error message
- Never use bare `except:` or catch `Exception` unless explicitly required

**Include context in error messages** — Use the format **"Attempted to do X. Failed with data Y because of Z."**:

- Include `{self.name}` in node error messages when available
- Include relevant parameter names, repo IDs, pipeline class names, provider, etc.
- Bad:
    ```python
    logger.warning("Invalid input received")
    return "Error: Processing failed"
    ```
- Good:
    ```python
    return f"Attempted to build pipeline. Failed with repo='{repo_id}' provider='{provider}' because '{pipeline_cls}' is not registered in _DRIVER_REGISTRY."
    ```

## Architecture Overview

**Top-level layout** (under `modular_diffusion_nodes_library/`):

- `nodes/` — the user-facing Griptape nodes (Build Pipeline, Generate Latent, VAE Encode/Decode, Noise/Empty/Add Latent, LoRA, ControlNet, Latent Math, Conditioning, Save Latent, etc.). Each node is registered in `griptape-nodes-library.json`.
- `latent_pipeline_drivers/` — per-model drivers (`flux`, `flux2`, `qwen`, `z_image`, `ltx`, `wan`, `wan_i2v`, `stable_diffusion_xl`, `stable_diffusion_3`, `flux_fill`, …) all extending `LatentPipelineDriver` in `base_driver.py`. `driver_factory.py` maps a diffusers pipeline class name → driver class.
- `standard_parameters/` — per-model **load-time** parameter sets (repo IDs, dtype, quantization, offload). Subclass `ModularDiffusionPipelineTypePipelineParameters`.
- `runtime_parameters/` — per-model **generate-time** parameter sets (prompt, negative_prompt, guidance, true_cfg, etc.). Subclass `DiffusionPipelineRuntimeParameters` — never re-add `num_inference_steps`, `seed`, or `generator`; the base class owns those.
- `parameters/` — shared parameter machinery: `providers.py` (the `Provider` enum), `pipeline_parameters.py` (runtime-parameter dispatch), `pipelinetype_parameters.py` (load-time dispatch + `MODULAR_PIPELINE_TYPE_PROVIDER_MAP`).
- `artifact_utils/` — `LatentArtifact`, `PipelineArtifact`, `InpaintMaskArtifact` and helpers exchanged between nodes.
- `pipeline_persistence/` — saving and loading pipelines for the Save Pipeline and Load Pipeline nodes: the Config Only recipe (`pipeline_recipe.py`, `recipe_codec.py`) and the Full Pipeline baked folder (`pipeline_baking.py`, `baked_config.py`, `baked_file_overrides.py`, `packed_quant_io.py`).
- `mixins/` — reusable behavior for nodes (live preview, cancellation, etc.).
- `misc/` — orthogonal helpers, notably `partial_denoise.py` (timestep slicing for multi-stage workflows).
- `utils/` — generic utilities (tensor helpers, dtype mapping, hashing).

**Driver contract and modular-blocks-first**: read [`.claude/rules/latent-drivers.md`](.claude/rules/latent-drivers.md) before touching `latent_pipeline_drivers/`, `nodes/`, or `misc/partial_denoise.py`. The public latent contract (unpacked, normalized) must not break.

**Provider / pipeline-class registration — the three places**

Adding a new diffusers pipeline requires touching all three:

1. `latent_pipeline_drivers/driver_factory.py` → `_DRIVER_REGISTRY` (pipeline class name → driver class)
2. `parameters/pipeline_parameters.py` → `set_runtime_parameters()` `match` (pipeline class name → runtime parameters class)
3. `parameters/pipelinetype_parameters.py` → a `LatentPipelineTypeParameters` subclass plus an entry in `MODULAR_PIPELINE_TYPE_PROVIDER_MAP` (`Provider` enum → type-parameters class)

A miss in any of the three surfaces as a confusing UI failure rather than an import error. See [dev/docs/adding-new-model.md](dev/docs/adding-new-model.md) for the full 6-step walkthrough.

**Every offered repo id must also be declared in the `model_catalog`** in `griptape-nodes-library.json`, and its catalog key added to the owning node's `model_usage` list. The HuggingFace dropdowns refuse an undeclared repo rather than allowing it, so a repo id added in Python alone is unusable at runtime. `tests/test_model_catalog_consistency.py` fails on the omission. This requires engine 0.97.0+ — see Step 6 of the walkthrough.

**Pipeline caching**

The Build Pipeline node caches the loaded pipeline in memory and reuses it across runs. Cache invalidation is driven by hashing the dict returned from `get_config_kwargs()` on the standard parameters. If a load-time parameter affects pipeline identity, it must appear there.

## Node Development

**Creating a node:**

1. Add the implementation under `modular_diffusion_nodes_library/nodes/<your_node>.py`, extending `BaseNode` from the engine.
2. Register it in `griptape-nodes-library.json` (category, metadata, file path). Give it its own `lifecycle_stage` (`ALPHA` for nodes, `LABS` for preconfigured workflows) and lowercase `tags`, per [`.claude/rules/new-node-metadata.md`](.claude/rules/new-node-metadata.md).
3. Restart the engine — the node appears under the **Diffusion** categories in the node picker.
4. **Document the node.** Add a page named after the node's class, `docs/nodes/<ClassName>.md`, following [dev/docs/node-doc-format.md](dev/docs/node-doc-format.md). Use the `document-node` skill.

**Naming a node:** read [`.claude/rules/node-naming.md`](.claude/rules/node-naming.md) before adding or renaming a node or parameter.

**Wiring a node to a model:**

- Load-time parameters (what repo, what dtype, what quantization) go in `standard_parameters/`.
- Runtime parameters (prompt, guidance, etc.) go in `runtime_parameters/`.
- All pipeline I/O goes through the driver — never call `DiffusionPipeline.__call__()` from a node directly.

**Modifying a node:** any change to a node's parameters, inputs, outputs, defaults, category, display name, or provider-specific behavior MUST be accompanied by an update to its `docs/nodes/<ClassName>.md` page in the same change. Invoke the `document-node` skill for the workflow.

## Verification

When adding a model or driver:

1. `uv run ruff format --check` + `uv run ruff check .` — clears lint/format.
2. The relevant `docs/nodes/<ClassName>.md` pages exist and match the changed code (per the `document-node` skill).
3. Open Griptape Nodes, drop a `LatentDiffusionPipelineBuilderNode`, select your provider + pipeline type, fill the repo, resolve.
4. Wire to a `DiffusionPipelineGenerateLatentNode` + VAE decoder; confirm an image/video is produced.
5. Test partial denoise by chaining two generate nodes (e.g. 0–10 then 10–20 steps).
6. Test cancellation mid-run.

## Changelog

`CHANGELOG.md` follows [Keep a Changelog 2.0.0](https://keepachangelog.com/en/2.0.0/). Each version is the `library_version` in `griptape-nodes-library.json`. Its readers are artists using these nodes and the agents that build workflows with them.

**Add an entry for every user-facing change** - In the same PR, add a file to `changelog.d/` holding the entry. User-facing means anything a user notices after updating the library: a node added, removed, or renamed; a parameter, default, or output that differs; a provider, pipeline type, or model added or retired; a saved workflow that loads or runs differently. After adding one, tell the user so they can review the wording.

**One file per entry, named for its type** - Never edit `## [Unreleased]` in `CHANGELOG.md` directly; `make check/changelog` rejects it. Create `changelog.d/<type>-<slug>.md`, where `<type>` is one of `added`, `changed`, `deprecated`, `removed`, `fixed`, or `security`, and `<slug>` is a few lowercase words joined by hyphens. The whole file is the bullet, with no heading. `make changelog` prints `[Unreleased]` with these files folded in. `changelog.d/README.md` is the same contract for humans.

**Skip what users never see** - Refactors, tests, CI, docs-only changes, and dev dependency bumps get no entry. Neither does a fix for a bug that never shipped in a version: edit or delete the entry that introduced it.

**Describe the result, not the code** - Name the node and parameter in backticks or by their editor label, say what the user sees now, present tense, one or two sentences. `Fixed` if the old behavior was a bug, `Changed` if it was intentional. Link the GitHub issue on its own last line. Leave out PR numbers and `@handles`. Wrap at about 100 characters, continuation lines indented two spaces.

**Mark breaking changes** - A change that makes a saved workflow stop working, or give a different result, without edits starts with `**Breaking:**`. Say what breaks and what to do about it.

**Leave `CHANGELOG.md` to the version bump** - Do not add version headings or link definitions. `make version/patch`, `make version/minor`, `make version/major`, and `make version/set` fold the `changelog.d/` entries into the new version section and delete them. Fixing a mistake in a released entry is fine.

## When in doubt

- **Existing drivers are the source of truth.** Pick the closest match and copy its structure.
- **Read the diffusers source** under `.venv/Lib/site-packages/diffusers` before assuming a modular block exists.
- **Don't bypass `LatentPipelineDriver.denoise_latent()`** for callback / partial-denoise / cancellation concerns — those are framework-level open problems.
- Check the developer docs in `dev/docs/` (see `dev/docs/adding-new-model.md`) and the path-scoped rules in `.claude/rules/` before re-deriving a subsystem's behavior. Verify against current source, since docs can drift.

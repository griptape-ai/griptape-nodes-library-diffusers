# Adding a New Model to the Diffusion Library

This guide walks through adding support for a new diffusion model (e.g., Stable Diffusion 3.5, HunyuanVideo 1.5) to `modular_diffusion_nodes_library/`.

---

## ⚠️ Read This First — Modular-Blocks-First Philosophy

**The long-term goal of this library is to use the [diffusers `ModularPipeline` block system](https://github.com/huggingface/diffusers/tree/main/src/diffusers/modular_pipelines) for ALL pipeline operations** — encode, decode, noise latent, add-noise, *and* the denoise loop. When adding a new model, **prefer modular blocks wherever they exist** for the diffusers pipeline you are integrating.

### Three blockers preventing full migration today

Three concerns currently force every driver to delegate the **denoise loop** to `DiffusionPipeline.__call__()` rather than to a modular block sequence. These are the open problems blocking the full migration:

1. **Partial denoise** — `PartialDenoisePipelineRunner` / `PartialDenoiseSchedulerProxy` in [`misc/partial_denoise.py`](../../modular_diffusion_nodes_library/misc/partial_denoise.py) intercept `pipe.scheduler.set_timesteps()` to slice the schedule for partial denoising. There is no equivalent injection point on a `ModularPipeline` denoise block.
2. **Callback / preview** — Step-end previews and progress are driven by `callback_on_step_end(pipe, i, _t, callback_kwargs)`, passed via `pipe_kwargs` to `DiffusionPipeline.__call__()` (see `LatentPipelineDriver.denoise_latent()` in [`latent_pipeline_drivers/base_driver.py`](../../modular_diffusion_nodes_library/latent_pipeline_drivers/base_driver.py)). Modular denoise blocks do not expose this hook.
3. **Cancellation** — Cancellation is implemented by setting `pipe._interrupt = True` inside the step callback (see `generate_latent_parameters.py`). `ModularPipeline` has no equivalent interrupt mechanism.

### What this means in practice

- **Encode / decode / create-noise / add-noise / encode-prompt** → use modular blocks via `self.modular_pipe.blocks.sub_blocks[...]` and `self._call_block(...)`. Every existing driver already does this; follow that precedent.
- **Denoise loop** → fall back to `DiffusionPipeline.__call__()` via the base class `denoise_latent()` (which handles partial-denoise, callback, cancellation, and inpaint routing for you). Only override `denoise_latent()` for model-specific kwarg munging — never to bypass the base class' callback/partial-denoise wiring.

When the three blockers above are resolved, drivers will be able to swap their denoise path to modular blocks without touching encode/decode logic. Designing your new driver around this split keeps it future-proof.

---

## Is this a new pipeline type or a runtime variant?

**Default to variant** — adding a runtime variant is cheaper and reuses already-loaded weights. Try the variant path first and only fall back to this guide when the test below fails.

**The test**: can `<NewPipelineClass>.from_pipe(base_pipe)` produce a *working* pipeline using the components already loaded on an existing base pipeline (UNet/transformer, VAE, text encoders, scheduler)?

- **Yes** → runtime variant. Stop and follow the `add-pipeline-variants` skill. Examples: ControlNet, inpaint, LTX's `LTXConditionPipeline`.
- **No** — the variant class needs a component the base pipeline does not have, or needs differently-shaped/-trained weights for an existing component → new pipeline type. Continue with this guide. Examples: WAN T2V vs WAN I2V (different UNet + image encoder), Flux vs Flux Fill (different transformer weights), Qwen vs Qwen Edit (different transformer + image conditioning).

## Keeping the orchestrator light

This library's nodes execute in a worker, and `diffusers`, `torch`, `transformers` and friends are
installed only there. The orchestrator imports every module under `nodes/` and constructs every node
class to draw the editor, without those packages. So a new model has to answer two questions on the
orchestrator — which parameters to show, and whether the configuration is valid — without reaching
the execution environment.

That is why the declarations above exist: `_pipeline_cls_path` instead of the class, `_component_slots`
instead of the `__init__` signature, `DriverSpec` instead of the driver. Each is paired with a test that
fails when it drifts from what it restates.

[CLAUDE.md](../../CLAUDE.md) has the full rules, under "Keep heavy dependencies out of import time" and
"Running in a worker". The two gates, both part of `make check`:

```bash
make check/edit-time-imports   # imports every node module and constructs every node class
make check/worker-safe         # no engine-manager reads during node execution
```

## The 6-Step Process

Adding a new model touches six concerns. We'll use **Stable Diffusion 3.5** as the running example.

```mermaid
graph TD
    A[1. Provider enum] --> B[2. Standard Parameters<br/>how to load]
    B --> C[3. Runtime Parameters<br/>UI for generation]
    C --> D[4. Driver<br/>encode/decode/denoise]
    D --> E[5. Registration<br/>3 registries]
    E --> F[6. Model catalog<br/>declare for licensing]
```

### Step 1 — Add a Provider (if new)

[`parameters/providers.py`](../../modular_diffusion_nodes_library/parameters/providers.py) is a `StrEnum`. Add an entry if your model family doesn't already exist:

```python
class Provider(StrEnum):
    ...
    STABLE_DIFFUSION_3 = "Stable Diffusion 3"
```

Skip only if the new model is a sibling checkpoint of an existing **architecture generation** (same transformer family, same text encoders) — in that case add it to the existing Provider's `get_pipeline_type_dict()` instead. A new architecture generation always gets its own Provider.

### Step 2 — Standard Parameters (pipeline loading)

Create `standard_parameters/<model>_parameters.py`. Subclass `ModularDiffusionPipelineTypePipelineParameters` from [`parameters/modular_pipeline_type_parameters.py`](../../modular_diffusion_nodes_library/parameters/modular_pipeline_type_parameters.py). Model after [`standard_parameters/stable_diffusion_sdxl_parameters.py`](../../modular_diffusion_nodes_library/standard_parameters/stable_diffusion_sdxl_parameters.py) for simple cases, or [`flux_parameters.py`](../../modular_diffusion_nodes_library/standard_parameters/flux_parameters.py) when multiple sub-component repos (text encoders, VAE) are exposed separately.

Required overrides:
- `_pipeline_cls_path` — where the diffusers pipeline class lives, as `"module:attribute"`. Not the class itself: naming it must not import diffusers. The attribute **must exactly match the key** in [`driver_factory.py`](../../modular_diffusion_nodes_library/latent_pipeline_drivers/driver_factory.py) `_DRIVER_REGISTRY`, since `pipeline_name` is derived from it.
- `_component_slots` — the component slots this pipeline exposes for override, in `ALLOWED_COMPONENT_SLOTS` order. Declared rather than read off the pipeline's `__init__` signature, which would import it; [tests/test_component_slots.py](../../tests/test_component_slots.py) checks the declaration against the pinned diffusers.
- `add_input_parameters()` / `remove_input_parameters()`
- `get_config_kwargs()` — returned to the builder node for hashing
- `get_build_data()` — picklable dict consumed by `build_pipeline_from_build_data()`
- `_build_pipeline_from_repo()` — classmethod that calls `from_pretrained(...)`. The base `build_pipeline_from_build_data()` routes here, or to the overrides-only path.
- `validate_before_node_run()` — pre-run validation errors. Anything that needs a real pipeline, driver class, or latent goes in `validate_in_execution_environment()` instead; see [Keeping the orchestrator light](#keeping-the-orchestrator-light).

Optional overrides on the base class:
- `is_prequantized()` → True for bnb-4bit models
- `supports_layerwise_casting()` → False if the transformer checks weight dtype before forward
- `requires_device_map()` → True for pipelines like GLM-Image that need `accelerate` device_map

#### Modular pipeline loading

For a Diffusers `ModularPipeline`, subclass
[`DiffusersModularPipelineParameters`](../../modular_diffusion_nodes_library/parameters/diffusers_modular_pipeline_parameters.py)
and implement `_build_modular_pipeline(build_data, overrides)`. Unlike in a classic pipeline type,
the overrides arrive there not yet loaded; `add_overrides` loads them in step 6. Declare
`_component_slots` for the editor and `supported_workflows` for the runtime block graph. Build data
must contain `base_repo_id` and the selected `revision` or `base_revision`.

`ModularPipeline.from_pretrained` loads no weights and takes no overrides, so
`_build_modular_pipeline` loads the components itself. The steps every modular pipeline needs are
functions in
[`modular_pipeline_loading.py`](../../modular_diffusion_nodes_library/component_loading/modular_pipeline_loading.py).
Call them in this order:

1. `open_modular_pipeline` reads the pipeline's blocks and component specs. To adjust optional
    processing steps, do it right after this call, e.g. Flux3 removes its prompt-expansion step when
    disabled.
2. `required_component_names` lists the components of the workflows you select.
3. `pending_component_locations` rejects an override the workflows do not use, and returns the
    components that still have to load from a repository, each with a `ComponentLocation` saying
    where from. An overridden component is not pending, so the steps below never load it from the
    repository.
4. Run any check that must fail before weights load, e.g. whether the GPU supports FP8.
5. `register_disk_backed_component` for each pending component that is kept on disk and reloaded each
    time it runs instead of being parked in RAM, e.g. MiniMax-H3's 62 GB text encoder. It reads only
    the component's config, so a missing checkpoint fails here, before any weights load. Take the
    component out of the pending ones, so step 7 does not load it.
6. `add_overrides` registers the overrides. Pass `dtypes` when a component needs its own data type,
    e.g. `{"vae": torch.float32}`, so an override of it loads in that type too.
7. Loop over the remaining pending components and load each one:
    - `load_component` for the usual case. Extra keyword arguments go to the component's
        `from_pretrained(...)`, e.g. `dtype=torch.float32`.
    - Your own code when `from_pretrained(...)` is not enough, e.g. Flux3's quantised transformer needs
        `from_single_file(...)`. Register the result with `pipe.update_components(...)`. Flux3 loads it
        before the loop, so a variant file that does not load fails before the repository's components.
8. `finish_modular_pipeline` checks that every required component loaded and lets the
    `ComponentsManager` place them.

[`minimax_h3_parameters.py`](../../modular_diffusion_nodes_library/standard_parameters/minimax_h3_parameters.py)
is the shortest example and
[`flux3_parameters.py`](../../modular_diffusion_nodes_library/standard_parameters/flux3_parameters.py)
the fullest.

Where a pending component loads from:

- If the pipeline's index names no repository for it, it loads from the base repository.
- A component in the base repository uses the base revision selected on the node.
- A component in another repository uses the revision from its index entry.
- The subfolder and variant come from the index entry.
- To load a component from a different repository, pass `load_component` your own
    `ComponentLocation`. It replaces the index entry completely: a revision or variant you leave out
    is not used.

If a component fails to load, the build stops with the original error.

`finish_modular_pipeline` sets `_manages_runtime_optimisation = True` so the optimiser does not move
models, replace CPU offloading or quantise/cast weights again. Attention/VAE slicing, VAE tiling and
CUDA settings still follow the normal optimisation settings where supported.

### Step 3 — Runtime Parameters (UI on the generate node)

Create `runtime_parameters/<model>_runtime_parameters.py`. Subclass `DiffusionPipelineRuntimeParameters` from [`runtime_parameters/runtime_parameters.py`](../../modular_diffusion_nodes_library/runtime_parameters/runtime_parameters.py). Model after [`flux_runtime_parameters.py`](../../modular_diffusion_nodes_library/runtime_parameters/flux_runtime_parameters.py).

Required overrides:
- `_add_input_parameters()` — register `Parameter` objects for prompt, negative_prompt, guidance_scale, true_cfg_scale, etc.
- `_remove_input_parameters()` — symmetric tear-down
- `_get_pipe_kwargs()` — collect parameter values into the dict passed to the pipeline

Do **not** add `num_inference_steps`, `generator`, or `seed` — the base class adds these.

### Step 4 — Driver (the core abstraction)

Create `latent_pipeline_drivers/<model>.py`. Subclass `LatentPipelineDriver` from [`base_driver.py`](../../modular_diffusion_nodes_library/latent_pipeline_drivers/base_driver.py).

**Read the `LatentPipelineDriver` docstring before writing a line.** It defines the binding contract for every public driver method:

> Public latents are **unpacked** (4-D image `[B, C, H/vae, W/vae]`, 5-D video `[B, C, T_lat, H/vae, W/vae]`) and **normalized** (~N(0,1)). Per-VAE whitening `(z - mean) / std` is applied inside `encode_media`; the inverse runs inside `decode_latent`. Model-specific packing (Flux, Qwen) is applied transiently in `_prepare_input_latent` / `prepare_output_latent` and never appears on the public surface. Public methods exchange `LatentArtifact` (with `source_shape` carried on the artifact / on the input `ImageMedia` / `VideoMedia` / `MaskMedia` dataclass), never raw tensors.

**Forwardable-signature contract (enforced at subclass time).** Four methods — `encode_media`, `decode_latent`, `create_noise_latent`, `add_noise_to_latent` — must match [`FORWARDABLE_METHOD_POSITIONAL`](../../modular_diffusion_nodes_library/latent_pipeline_drivers/_base_driver_forwardable_signature.py) **exactly**: same parameter names, same order, no extra positional or kw-only parameters, no `*args`/`**kwargs`. Driver-specific tunables are NOT permitted on these methods — route them through the driver-namespaced sub-bag on `LatentArtifact.meta` via `_make_latent_artifact(..., meta=...)` and read them back with `read_driver_meta(...)`. See [`driver_types.py`](../../modular_diffusion_nodes_library/latent_pipeline_drivers/driver_types.py) (`META_DRIVER_KEY`, `read_driver_meta`, `GeneratorState`) and the SDXL `_KIND_META_KEY` pattern in [`stable_diffusion_xl.py`](../../modular_diffusion_nodes_library/latent_pipeline_drivers/stable_diffusion_xl.py) for the canonical shape.

**Reproducible RNG via `GeneratorState`.** Every forwardable method takes a `GeneratorState` instead of a raw `seed`. Build a real generator with `generator_state.to_generator()`, then stamp the post-call state onto the returned artifact via `_make_latent_artifact(..., meta=GeneratorState.from_generator(g).as_meta())` so downstream same-driver calls can resume the same RNG stream with `GeneratorState.from_artifact(latent)` rather than restarting from the UI seed. **Exception: `encode_media` does NOT stamp the generator state** — VAE encoding consumes the generator (for the sampling step) but does not advance an RNG chain that downstream nodes need to continue. Whether to carry any other driver-namespaced meta on the encoded output is up to the driver. The generator round-trip applies to `create_noise_latent`, `add_noise_to_latent`, and the denoise output.

Required overrides:

| Method | Signature | Implementation guidance |
|---|---|---|
| `_create_modular_pipe()` | `() -> ModularPipeline` | Call the diffusers `*AutoBlocks().init_pipeline()` for your model. Modular-first. |
| `can_make_control_pipe_from_standard()` | classmethod | Return False unless you implement ControlNet. |
| `create_noise_latent()` | `(source_shape, generator_state) -> LatentArtifact` | Prefer the diffusers modular `PrepareLatents` block via `self._call_block(...)`. See [`stable_diffusion_xl.py`](../../modular_diffusion_nodes_library/latent_pipeline_drivers/stable_diffusion_xl.py) `_SDXLPrepareNoiseLatentStep`. Return via `_make_latent_artifact`. |
| `encode_media()` | `(media: ImageMedia \| VideoMedia, generator_state) -> LatentArtifact` | Single entry point for image and video. Image-only drivers raise `NotImplementedError` for `VideoMedia` and vice versa. Use `self.modular_pipe.blocks.sub_blocks["vae_encoder"]` where available. Apply VAE whitening. |
| `decode_latent()` | `(latent: LatentArtifact) -> Image \| list[Image] \| np.ndarray` | Use `self.modular_pipe.blocks.sub_blocks["decode"]` where available. Apply inverse whitening. `source_shape` is on the input artifact. |
| `add_noise_to_latent()` | `(latent, generator_state, num_inference_steps, start_step) -> LatentArtifact` | Prefer modular e.g.`Img2ImgSetTimesteps` + `Img2ImgPrepareLatents` block sequence. |

Optional overrides:
- `_prepare_input_latent` / `prepare_output_latent` — pack/unpack for transformers that use sequence-packed latents (Flux, Qwen)
- `_extract_latents_from_output()` — return `pipe_output.frames` for video, default `images` for image
- Video models: set the `produces_video = True` and `video_fps` ClassVars, and restate them in the driver's `DriverSpec` (Step 5a)
- `encode_prompt()` — only if your text encoder block needs extra inputs beyond `prompt`/`negative_prompt`
- `denoise_latent()` — **only for kwarg munging** (e.g., LTX building video conditions, WAN i2v extracting first/last frames). Signature: `(latent, num_inference_steps, generator_state, callback=None, start_step=0, end_step=-1, return_fully_denoised=False, **kwargs)`. Always end by calling `super().denoise_latent(...)` so partial-denoise, callback, cancellation, and inpaint hooks keep working.
- `_inpaint_pipeline_class` ClassVar — set to the inpaint pipeline class to enable inpainting
- `_get_temporal_alignment()` — override in video drivers to return the temporal compression ratio; `(num_frames - 1)` must be divisible by this value. Typically `pipe.vae_scale_factor_temporal`. Return `None` (the base default) for image-only drivers. The base `validate_dimensions` and `align_dimensions` both call this automatically — most video drivers need only override this primitive.
- `_get_spatial_alignment()` — return the pixel-space divisor for height and width. Typically `pipe.vae_scale_factor_spatial * pipe.transformer.config.patch_size[1]`. **This applies to image pipelines too** — `VaeEncodeNode` and `VaeMaskEncodeNode` validate spatial alignment for all media types.
- `validate_dimensions(height, width, num_frames)` — override **only** when the alignment constraint cannot be expressed as a single divisor (e.g., HunyuanVideo I2V uses aspect-ratio bucketing via `video_processor.calculate_default_height_width` rather than a modulo check). If `_get_temporal_alignment` and `_get_spatial_alignment` are sufficient, do not override this. Always override `align_dimensions` in the same change to keep the two consistent: dimensions that pass `validate_dimensions` must be exactly the dimensions `align_dimensions` produces.
- `align_dimensions(height, width, num_frames)` — override alongside `validate_dimensions` when the same non-divisor alignment applies. Returns `(aligned_h, aligned_w, aligned_frames)`. Must be consistent with `validate_dimensions` — both methods are called by `NoiseLatentNode`, `VaeEncodeNode`, and `VaeMaskEncodeNode` under the `enable_auto_resize` config flag (see `griptape-nodes-library.json`).

### Step 5 — Register in three places

**a) [`latent_pipeline_drivers/driver_factory.py`](../../modular_diffusion_nodes_library/latent_pipeline_drivers/driver_factory.py)** — map pipeline class name → `DriverSpec`. The driver is named as `"module:attribute"`, and the spec restates the driver's own class attributes so the orchestrator can decide which parameters to show without importing diffusers:

```python
_DRIVER_REGISTRY: dict[str, DriverSpec] = {
    ...
    "StableDiffusion3Pipeline": DriverSpec(
        "stable_diffusion_3:StableDiffusion3LatentPipelineDriver",
        produces_video=False,
        video_fps=16,
        supports_inpainting=True,
    ),
}
```

`produces_video` and `video_fps` must equal the driver's ClassVars, and `supports_inpainting` must say whether it sets `_inpaint_pipeline_class`. [tests/test_driver_specs.py](../../tests/test_driver_specs.py) fails when a restatement drifts from the driver it describes.

**b) [`parameters/pipeline_parameters.py`](../../modular_diffusion_nodes_library/parameters/pipeline_parameters.py)** — add a `case` in `set_runtime_parameters()`:

```python
case "StableDiffusion3Pipeline":
    self._runtime_parameters = StableDiffusion3PipelineRuntimeParameters(self._node)
```

**c) [`parameters/pipelinetype_parameters.py`](../../modular_diffusion_nodes_library/parameters/pipelinetype_parameters.py)** — create a `LatentPipelineTypeParameters` subclass and register it in `MODULAR_PIPELINE_TYPE_PROVIDER_MAP`:

```python
class LatentStableDiffusion3PipelineTypeParameters(LatentPipelineTypeParameters):
    @classmethod
    def get_pipeline_type_dict(cls):
        return {"StableDiffusion3Pipeline": StableDiffusion3PipelineParameters}

MODULAR_PIPELINE_TYPE_PROVIDER_MAP = {
    ...
    Provider.STABLE_DIFFUSION_3: LatentStableDiffusion3PipelineTypeParameters,
}
```

### Step 6 — Declare the model in the catalog (required, engine 0.97.0+)

Every repo id a node can offer must appear in the `model_catalog` declaration under `metadata.declarations` in [`griptape-nodes-library.json`](../../griptape-nodes-library.json). This is what license policy gates on. **Adding a repo id in Python without declaring it here makes the model unusable**: the HuggingFace dropdowns run with `refuse_unrecognized` on, so an undeclared repo is refused with *"is not one of the models this node library declares"* rather than silently allowed.

Add your model under the provider that holds its **licensing authority**. Our Stable Diffusion 3.5 example is licensed by Stability AI, so it goes in the existing `stability` provider block:

```json
"stability": {
  "display_name": "Stability AI",
  "terms_url": "https://huggingface.co/stabilityai",
  "models": {
    "md_stable_diffusion_3_5_large": {
      "display_name": "Stable Diffusion 3.5 Large",
      "provider_model_id": "stabilityai/stable-diffusion-3.5-large",
      "family": "Stable Diffusion 3",
      "key_support": "REQUIRES_CUSTOMER_KEY",
      "notes": "Gated repo under the Stability Community License; requires accepting the license and an HF token."
    }
  }
}
```

Add a new provider block only when no existing one holds the licensing authority.

- `provider_model_id` is the exact HuggingFace `owner/name` — it must match the literal in your parameters module character-for-character, since that string is what a dropdown value reduces to.
- The catalog key (`md_*`) is the stable handle; add it to the `model_usage` `model_ids` list on the node that offers the model. This may be the Build Pipeline, Load ControlNet, Upsample Latent, or Convert Latent to Media node.
- `key_support` is `REQUIRES_CUSTOMER_KEY` for gated repos or `NO_KEY_REQUIRED` for open ones.
- **Provider id keys licensing authority, not the hosting org.** A derivative that inherits a base model's terms is keyed to the base authority — e.g. `InstantX/FLUX.1-dev-Controlnet-Union` keys to `black_forest_labs`, not `instantx`, or a provider-scoped policy rule would miss it. `test_flux_derivatives_key_to_black_forest_labs` guards this.

[`tests/test_model_catalog_consistency.py`](../../tests/test_model_catalog_consistency.py) walks the Python sources and fails if a repo id exists in code but not in the catalog, so `make check` catches an omission before review.

---

## Verification

1. Run `make check` to catch type/lint errors, plus the catalog-consistency tests from Step 6.
2. In Griptape Nodes, add a Build Pipeline node to a workflow. Select a provider and pipeline type, enter the repo ID, and resolve the node.
3. Connect the Build Pipeline node's output to Generate Latent, then connect Generate Latent to Decode Media. Verify that the workflow produces an image or video.
4. Test partial denoise by chaining two generate nodes (e.g., 0–10 then 10–20 steps).
5. Test cancellation mid-run.

---

## When in doubt

- **Existing drivers are the source of truth.** Pick the closest match to your model and copy its structure.
- **Read the diffusers source** under `.venv/Lib/site-packages/diffusers` before assuming a modular block exists.
- **Don't bypass the base class `denoise_latent`** for callback/partial-denoise concerns — the three blockers above are open problems and must be solved at the framework level, not per-driver.

# Changelog

All notable changes to the Diffusion Library will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/2.0.0/), and each version is
the `library_version` in `griptape-nodes-library.json`.
**Breaking** marks a change that can stop a saved workflow from working without edits.

## [Unreleased]

<!-- Entries go in changelog.d/, one file each. See changelog.d/README.md. -->

## [0.10.0] - 2026-12-04

### Added

- `Generate Latent` supports masked denoising using the Differential Diffusion technique
  ([paper](https://arxiv.org/abs/2306.00950)). Connect the `Set Latent Mask` output to
  `input_latent` and the mask is applied at every denoising step instead of switching to an
  inpaint pipeline. White areas are redone, black areas stay close to the original, and gray areas
  are given less time to change, so edits blend smoothly. It works with Flux, Flux Kontext, Flux 2,
  Flux 2 Klein, Flux 3, Qwen Image, Qwen Image Edit, Stable Diffusion 3, SDXL, and Z-Image, and
  honors `add_noise`, `start_step`, and `end_step`. Other pipelines, schedulers that take more than
  one model call per step report an error when a masked latent is
  connected.
- The MiniMax-H3 provider in the Pipeline Builder has a new reference-to-video pipeline type,
  `MiniMaxH3Ref2VAModularPipeline`. It generates video with a soundtrack from up to 9 images and up
  to 3 video clips of at least 2 s each. Connect them to `references` on Generate Latent through the
  Set Reference Media nodes: one image node, plus one video node per clip. Audio in the clips is
  discarded. If the clips add up to more than 15 s, they are trimmed to fit and the trimming is
  logged. Latents work with either MiniMax-H3 pipeline type. Encode Media accepts video for
  MiniMax-H3, and Generate Latent with `add_noise` on can run Video-to-Video from an encoded
  MiniMax-H3 video, re-noising its soundtrack too.
- The library now ships a docs page for every node, every workflow node (5) and every workflow
  template (26), shown in the editor's Docs panel, along with a library overview and guides.
- Build Pipeline now defaults to Qwen Image 2.1 when selecting the Qwen provider and offers Qwen Image 2.1
  Turbo as an alternative. Generate Latent supports up to 10 reference images, Image-to-Image, partial
  denoising, masked denoising, and RGBA latents for these models.
  Create Noise Latent shows a warning for Qwen Image 2.1 models when the size is not one of the seven
  supported aspect-ratio sizes.
- Added the `QwenImage21Panorama` workflow template: a 360° panorama from one reference photo with
  Qwen Image 2.1, plus a seam-fix pass.
- `Generate Latent` has a `return_fully_denoised` option. When on, the last step before
  `end_step` is aimed at a fully clean latent instead of the next point on the schedule, so you
  can stop early and still get a denoised result. It also works with a masked latent.
- Added a `Set Latent Mask` node. It takes an image or video latent and a mask image and bundles
  them into one output. The mask can come from the red, green, blue, or alpha channel, and can be
  inverted, grown or shrunk, and blurred. The `output_mask` image shows the final mask after those
  options are applied.

### Changed

- **Breaking:** `Latents Composite Mask` now uses an `ImageUrlArtifact` mask and defaults to the red
  channel. Update workflows that rely on the previous input type or alpha default. The mask is also
  available as an output.
- **Breaking:** WAN VACE grays out the white (generate) region of `source_media` before generating
  when a `mask` is connected, which improves object removal. Existing masked workflows give
  different results; turn off the new `gray_masked_source` option to keep the original pixels for
  edits like recoloring.
  [#151](https://github.com/griptape-ai/griptape-nodes-library-diffusers/issues/151)
- The node picker categories are renamed from `ModularDiffusion/...` to `Diffusion/...`. Saved
  workflows are unaffected.
- The library is now `STABLE`, though individual nodes may still be `BETA`, `ALPHA`, or `LABS`.
  Some nodes, categories, and parameters have been renamed. Saved workflows are unaffected.
- MiniMax-H3 pipelines in the Pipeline Builder no longer park the 62 GB Qwen3-VL text encoder in system
  RAM when it is moved off the GPU. Its weights are dropped and reloaded from the model files on disk
  the next time it runs, which greatly reduces the RAM held between runs and helps a repeated Generate
  Latent run. `Build Pipeline` also now loads MiniMax-H3 entirely from the downloaded revision you select, 
  instead of failing when offline.
- All nodes now inherit the library's Labs lifecycle stage instead of declaring an individual stage.

### Fixed

- `Decode Media` reopened from a saved video workflow shows only `fps` and `output_video`, not
  `output_image` as well, even when the `pipeline` value was not saved.
  [#146](https://github.com/griptape-ai/griptape-nodes-library-diffusers/issues/146)
- `Encode Media` reopened from a saved video workflow shows only `input_video`, not `image` as
  well, and checks the video input instead of asking for an image, even when the `pipeline` value
  was not saved.
  [#146](https://github.com/griptape-ai/griptape-nodes-library-diffusers/issues/146)
- Inpainting with a Flux Fill pipeline now uses the inpaint strength set on the masked media,
  instead of always regenerating the masked region at full strength.
  [#144](https://github.com/griptape-ai/griptape-nodes-library-diffusers/issues/144)
- `Build Pipeline` now loads the Z-Image text encoder from a Hugging Face repo, local folder or
  GGUF, instead of failing with `PreTrainedModel does not define config_class`.
  [#134](https://github.com/griptape-ai/griptape-nodes-library-diffusers/issues/134)
- Fixed `Generate Media Latents` applying the wrong strength when LTX-2 HDR IC-LoRA was given several
  video references of different lengths. Shorter references are now padded to the longest by repeating
  their last frame, and a log warning names each padded video. An image reference mixed with a longer
  video stops with an error, because an image can't be padded without becoming a video.
- A generation that fails with a LoRA applied now reports the actual error, instead of wrapping it
  in "Attempted to activate LoRAs" when the LoRAs had loaded fine.
  [#150](https://github.com/griptape-ai/griptape-nodes-library-diffusers/issues/150)
- `Generate Latent` with an LTX-2 IC-LoRA, HDR included, no longer fails when the reference video's
  frame count isn't `1 + 8k` (for example 120 frames). The reference is padded by repeating its last
  frame up to the next valid count, or trimmed to fit the output length.
  [#150](https://github.com/griptape-ai/griptape-nodes-library-diffusers/issues/150)
- Clearing the pipeline cache now unloads ModularPipeline components and removes their offload hooks,
  releasing manager-held model weights before the next build. Models are freed straight from the GPU
  instead of being copied into system RAM first, so clearing a large pipeline no longer spikes RAM.
- `Build Pipeline`'s model download and refresh buttons now work right after a workflow or template
  loads, instead of failing with `no handler was available` until the node is refreshed.
  [#148](https://github.com/griptape-ai/griptape-nodes-library-diffusers/issues/148)

## [0.9.0] - 2026-11-11

### Added

- `Composite Latents with Mask` has a placement editor: drag the source over the destination, or use the
  position presets, to set `x_offset` and `y_offset`. It also toggles `resize_source`, and stays in
  step with those parameters. Latent sizes appear after the node has run once.
  [#116](https://github.com/griptape-ai/griptape-nodes-library-diffusers/issues/116)
- Added `Convert Latent to Media`, which currently supports only the LTX-2.5
  diffusion decoder. LTX-2.5 uses chunked neighborhood attention by default to keep decoder memory
  use bounded. This node is intended to host future operations that transform latents into media.
- `Composite Latents with Mask` accepts negative `x_offset` and `y_offset`, so the source can hang off the
  top or left edge of the destination. The sliders and the placement editor both allow it.
  [#126](https://github.com/griptape-ai/griptape-nodes-library-diffusers/issues/126)
- Save EXR Sequence writes float RGB images or video frames as numbered OpenEXR files, preserving
  the input values and allowing float16 or float32 output.

### Changed

- **Breaking:** Decode HDR Media no longer saves EXR files itself. Workflows using its EXR
  settings must connect the new `raw_media` output to Save EXR Sequence; tone-mapped previews remain
  available from the decoder.

### Fixed

- Image preview intermediates are saved under the static files folder instead of the project
  outputs, and Enable Directory Cleanup now trims the folder they are actually written to.
  [#129](https://github.com/griptape-ai/griptape-nodes-library-diffusers/issues/129)
- `Create Noise Latent` now picks a new seed on each run when `randomize_seed` is on, and locks the
  `seed` field while it is. It used the same seed, and so the same noise, on every run.
  [#127](https://github.com/griptape-ai/griptape-nodes-library-diffusers/issues/127)

## [0.8.0] - 2026-11-03

### Added

- Flux3 is available as a provider in the Build Pipeline node, with base (`Flux3Pipeline`) and
  distilled (`Flux3DistilledPipeline`) pipelines, `fp8r` and `nvfp4` quantized transformer variants,
  and an optional prompt upsampler.
- Two new templates show Flux3 layout control from text and from a reference image.
- Five ready-made nodes under `ModularDiffusion/Preconfigured` (Text to Image, Image to Image,
  Inpaint Image, Text to Video, First/Last Frame to Video) each run a complete pipeline from a single
  node, so you can generate without learning the individual nodes.
- A new Estimate Pipeline Memory node shows a per-component weight and activation breakdown for a
  pipeline and latent, including stacked ControlNets, LoRA adapters, and tiled VAE decoding.
  Estimates are approximate and lean toward overestimating.
- The Build Pipeline node accepts connected strings for `provider`, `pipeline_type`, and the model
  repo, so another node can choose the model. A connected repo overrides the picker selection.
- Generate Latent accepts connected integers for `start_step` and `end_step`, so another
  node can set the denoising range.
- A new command-line tool, `estimate-workflow-memory`, takes a generated workflow `.py` file and
  prints its estimated GPU memory (or JSON with `--json`), without starting Griptape Nodes or
  loading model weights. Run it with `uv run estimate-workflow-memory <workflow.py>`.

### Changed

- The library requires Griptape Nodes engine 0.105.0 or later (previously 0.100.2).
  Update the engine before updating the library.
- Nodes now run in a separate worker process, with the heavy packages (PyTorch, Diffusers, and
  related libraries) installed into the worker's own environment. The editor loads without
  importing them.
- Diffusers is updated from 0.41.0 to 0.42.0.
- Create Noise Latent, Generate Latent, Encode Media, and Decode Media free
  unused PyTorch GPU cache after each run, so VRAM reserved by one stage is available to the next.

### Fixed

- Loading a saved workflow no longer modifies the graph.
- Create Noise Latent now produces correctly shaped latents for Flux Fill pipelines.
- LTX2 no longer fails on Apple Silicon (MPS) during RoPE computation or audio decoding.

[Unreleased]: https://github.com/griptape-ai/griptape-nodes-library-diffusers/compare/v0.10.0...HEAD
[0.10.0]: https://github.com/griptape-ai/griptape-nodes-library-diffusers/compare/v0.9.0...v0.10.0
[0.9.0]: https://github.com/griptape-ai/griptape-nodes-library-diffusers/compare/v0.8.0...v0.9.0
[0.8.0]: https://github.com/griptape-ai/griptape-nodes-library-diffusers/compare/v0.7.1...v0.8.0

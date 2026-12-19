---
description: Makes a video with a soundtrack from a text prompt with MiniMax-H3, using a GGUF file in place of the model's transformer.
when_to_use: Use it when MiniMax-H3's 62 GB transformer is too large for your graphics card. You supply the GGUF file yourself.
---

This workflow makes a video with a soundtrack from a text prompt with MiniMax-H3, using the `MiniMaxH3ModularPipeline` type. The transformer comes from a GGUF file, a compressed copy of its weights that needs much less memory. Every other part of the model comes from the Hugging Face repo.

The template prompt describes a dormouse in a spacesuit planting a flag on a moon made of cheese, and the sounds that go with it.

## What it connects

1. [Load Component](../nodes/LoadComponent.md) loads the transformer from the GGUF file. In the template it is named Load Transformer (GGUF). It is set to Transformer with the Single File source, and it goes to the Transformer port on Build Pipeline.
1. [Build Pipeline](../nodes/LatentDiffusionPipelineBuilderNode.md) loads the model and uses the GGUF transformer in place of the one in the repo. In the template it is named Modular Diffusion Pipeline Builder.
1. [Create Noise Latent](../nodes/NoiseLatentNode.md) sets the video size and the length. It makes a [latent](../guides/what-is-a-latent.md), the compressed form of a video that the model works in, filled with noise from its seed. In the template it is named Create Noise Latents.
1. [Generate Latent](../nodes/DiffusionPipelineGenerateLatentNode.md) holds the prompt and makes the video. In the template it is named Generate Media Latents. See [MiniMax-H3](../guides/generate-latent-by-model.md#minimax-h3) for the settings specific to this model.
1. [Decode Media](../nodes/VaeDecodeNode.md) turns the result into a video with its soundtrack. The video always plays at 24 frames per second.
1. A note named MiniMax-H3 Setup repeats the setup steps.

## Hardware

The GGUF file replaces the transformer, which is about 62 GB in the repo. The text encoder, also about 62 GB, still comes from the repo. It stays on disk and is loaded each time it is needed, so do not delete the downloaded files from the cache after the first run. See [MiniMax-H3](../guides/build-pipeline-by-model.md#minimax-h3).

## Steps

1. Open the **MiniMax-H3 Text to Video (GGUF Transformer)** template from the workflow templates. If Build Pipeline shows an **Open Model Manager to Download** button, click it and wait for the download to finish. The repo supplies the text encoder, the VAEs, the schedulers, the tokenizer, the processor and the config for the GGUF transformer.
1. Get a MiniMax-H3 GGUF transformer for text and keyframes, with `fl2va` in its name, not the reference-to-video one with `ref2va` in its name. The template looks for it at `assets/models/minimax-h3/minimax_h3_fl2va-Q4_K_M.gguf` in the folder the workflow is saved in. To use a file somewhere else, set `file_path` on Load Transformer (GGUF).
1. Edit the prompt in Generate Media Latents. Describe the sounds as well as the picture.
1. Run the workflow.

## Defaults

- Model: MiniMax-H3 (`MiniMaxAI/MiniMax-H3`), with the `MiniMaxH3ModularPipeline` type.
- Transformer: `minimax_h3_fl2va-Q4_K_M.gguf`, loaded with the Single File source.
- Size: 672 x 384, set on Create Noise Latents.
- Length: 124 frames, set as `num_frames` on Create Noise Latents. About 5.2 seconds at 24 frames per second.
- Steps: 20.
- Seed: 42 on Create Noise Latents and on Generate Media Latents.

## Tips

- Add Noise is off in Generate Latent, because Create Noise Latents already supplies the noise. The seed on Create Noise Latents decides how the video starts. See [When noise is added](../guides/what-is-a-latent.md#when-noise-is-added).
- To make the video start or end on a given image, connect a [Set Reference Media](../nodes/MediaGenConditioningNode.md) node to `reference_images` on Generate Latent.
- You can replace the text encoder as well. Connect a second Load Component, set to Text Encoder, to the Text Encoder port on Build Pipeline. A text encoder you supply is held in main memory instead of being read from disk.
- There is no guidance setting or negative prompt for MiniMax-H3.
- LoRAs are not supported with MiniMax-H3.
- For how replacing a part of a model works, see [Component overrides](../guides/how-pipelines-work.md#component-overrides).

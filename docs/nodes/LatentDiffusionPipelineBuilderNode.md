---
description: Loads a model once and keeps it ready, so Generate Latent, Encode Media, Decode Media and the other nodes in the flow can reuse it.
when_to_use: Use it to start any diffusion workflow, to choose the model family (`provider`), the variant (`pipeline_type`), the checkpoint and the memory settings.
---

## When to use it

This node loads the image or video model you want to use and keeps it ready. The loaded model, together with its supporting parts, is called a pipeline. [How pipelines work](../guides/how-pipelines-work.md) gives the overview. Diffusion models make an image or video by cleaning noise out of a starting point.

Every diffusion workflow starts here. Pick the `provider` (the model family) and the checkpoint, set how memory is used, and connect `pipeline` to each node that needs the model.

The pipeline is built once and kept in memory. Changing a load-time setting, such as the checkpoint, the memory settings or the LoRAs (small add-on files that change a model's style), rebuilds it. Prompts and step counts are set on other nodes and never trigger a rebuild.

MiniMax-H3, Flux3 and WAN Animate 2 manage their own memory, so they ignore the memory settings below: quantization (storing the model at lower precision to save memory), layerwise casting (storing the main part of the model in a compact format and converting it layer by layer as it runs) and CPU offload (keeping idle parts in your computer's main memory instead of on the graphics card (GPU)). These settings are explained in [Memory settings](../guides/how-pipelines-work.md#memory-settings). The WAN, WAN I2V, WAN Animate, WAN VACE and HunyuanVideo 1.5 pipelines also ignore CPU offload.

LTX2 has three pipeline types. `LTX2Pipeline` lists the LTX-2.3, LTX-2.3 Distilled and LTX-2 checkpoints in `model`. `LTX-2.5 Distilled` and `LTX-2.5 Full (SFT)` are separate pipeline types in the list, both built from one LTX-2.5 repo. See [Build Pipeline by model](../guides/build-pipeline-by-model.md).

Qwen Image 2.1 is the `QwenImage21Pipeline` type under the `Qwen` provider, with a standard and a Turbo checkpoint. See [Qwen Image 2.1](../guides/build-pipeline-by-model.md#qwen-image-21).

## What it needs

- A model downloaded in Model Manager. See [Hugging Face and Diffusers](../guides/hugging-face-and-diffusers.md) for gated models and the cache. Nothing is downloaded when the pipeline is built.
- The same model family for any LoRA, ControlNet or component override you connect.
- Enough graphics card memory for the model. See the memory settings in [the guide](../guides/how-pipelines-work.md#memory-settings).

## Where it fits

```text
[Build Pipeline] → Create Empty Latent → Generate Latent → Decode Media
```

## Preview

![Build Pipeline node with a provider, a pipeline type, a model and memory settings](../assets/nodes/pipeline-builder.png)

## Example

You are generating a clean plate with Flux. Set `provider` to `Flux`, `pipeline_type` to `FluxPipeline` and pick the Flux checkpoint in `model`. Connect `pipeline` to Create Empty Latent, Generate Latent and Decode Media. All three share the one loaded model. Set `provider` first, because changing it returns `pipeline_type` and the model settings to their defaults.

## Parameters

### provider

The model family: `Flux`, `Flux2`, `Flux3`, `HunyuanVideo 1.5`, `LTX`, `LTX2`, `MiniMax-H3`, `Qwen`, `Stable Diffusion`, `Stable Diffusion 3`, `WAN` or `Z-Image`. Changing it resets `pipeline_type` to the first type of the new family and returns the model settings to their defaults. Connections stay where the setting names match. Memory settings and LoRAs keep their values, and the component override ports follow the new pipeline type. You can connect a string to drive it.

### pipeline_type

The variant within the family, such as `FluxPipeline` or `WanImageToVideoPipeline`. It decides what the pipeline can do, which checkpoints are offered and which settings appear. You can connect a string to drive it. Setting a type that belongs to another family switches `provider` to match.

### model

The checkpoint, chosen from the models downloaded for this pipeline type. A standard entry is a model in Diffusers format. To use a single-file checkpoint, connect a [Load Component](LoadComponent.md) node to a component override instead. Models your license does not allow are listed but marked as not permitted, and the run stops with a message if you pick one. You can connect a string, which replaces the picker.

### memory_optimization_strategy

`Manual` (default) shows the memory settings. `Automatic` hides them, including `quantization_mode`, and chooses settings from the graphics card memory available. The individual settings are described in [Memory settings](../guides/how-pipelines-work.md#memory-settings).

### quantization_mode

`None` (default), `fp8`, `int8` or `int4`. Shrinks the model weights. Each step saves more memory and costs more quality and speed. Models that already ship quantized weights skip it. Most models shrink the transformer as they load, so they need less memory to build. The VAE barely shrinks, so most of the saving comes from the transformer. `int4` needs a CUDA graphics card; `int8` and `fp8` do not. With `int4`, the weights are placed on the graphics card before they are shrunk, so the card needs room for the parts being built at once. A part you swap in through [component overrides](#component_overrides) is shrunk too, unless it is already compressed, like a GGUF transformer, which is left as it is. A Full Pipeline save keeps the quantized weights.

### loras

Connect one or more [Load LoRA](LoadLora.md) nodes. They are fused into the model weights. Changing or removing one rebuilds the pipeline. To change LoRAs between runs without a rebuild, use [Apply Runtime LoRA](LoraActivationPipelineNode.md) instead.

### component_overrides

Shown as **Component Overrides**. A group of ports, one per part of the model, such as [Transformer or UNet](../guides/what-is-a-transformer.md), [VAE](../guides/what-is-a-vae.md), [Text Encoder or Tokenizer](../guides/what-is-a-text-encoder.md) or [Scheduler](../guides/what-is-a-scheduler.md). Connect a [Load Component](LoadComponent.md) node to a port to replace that part of the model with your own weights. A note on the group explains what an override does. On the Transformer, Reference Transformer, UNet and VAE ports, a note explains what a config file is and links to the right one on Hugging Face for your model. If a replacement file is loaded with a different model's config than the one you picked, a warning appears in `logs`. WAN Animate 2 has no ports. Messages for replacements that do not fit are in [Component overrides](../guides/how-pipelines-work.md#component-overrides).

### pipeline

The built and cached pipeline. Connect it to every node that takes a `pipeline` input.

### logs

Build messages, including the pipeline's configuration hash.

## Tips

- If the model does not fit in graphics card memory, try these in order: set `quantization_mode` to `int8` or `int4`, set `cpu_offload_strategy` to `Model`, turn on `vae_slicing`. Each trades some speed for memory.
- If a LoRA has no effect, check that it was trained for the same model family as `provider`, and that it is connected to `loras`.
- The cache is held in memory. After a restart, the next run builds the pipeline again.

## See also

- [Load ControlNet](ControlNetNode.md) and [Apply ControlNet](ControlNetDiffusionPipelineBuilderNode.md)
- [Load LoRA](LoadLora.md)
- [Load Component](LoadComponent.md)
- [How pipelines work](../guides/how-pipelines-work.md)
- [Build Pipeline by model](../guides/build-pipeline-by-model.md)
- [Generate Latent](DiffusionPipelineGenerateLatentNode.md)

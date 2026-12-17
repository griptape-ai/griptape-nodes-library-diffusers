---
description: Saves a pipeline to disk, either as a small recipe that rebuilds it or as a folder that holds the built weights.
when_to_use: Use it to reuse a pipeline without setting it up again, or to keep a built pipeline with its LoRAs and quantization already applied.
---

![Save Pipeline](../assets/nodes/save-pipeline.png)

Connect the pipeline from [Build Pipeline](LatentDiffusionPipelineBuilderNode.md) or [Load Pipeline](LoadPipelineNode.md), pick a save mode, and choose where to write it. Open the result later with [Load Pipeline](LoadPipelineNode.md).

## Where it fits

```text
Build Pipeline → [Save Pipeline]
Load Pipeline → Generate Latent → Convert Latent to Media
```

## Parameters

### save_mode

**Config Only** writes a small YAML recipe that records the model, the LoRAs and the quantization. Loading it rebuilds the pipeline, fuses and quantizes again, and attaches runtime LoRAs.

**Full Pipeline** writes the built weights to a folder, including fused LoRAs and quantized weights. Runtime LoRAs are copied into a `loras` folder and attached again on load. Changing the mode switches the picker between a file and a folder and resets the path to that mode's default.

Full Pipeline is refused for these pipelines. Use Config Only for them instead.

- Pre-quantized models, for example `diffusers/FLUX.2-dev-bnb-4bit` or `black-forest-labs/FLUX.2-dev-NVFP4`.
- Modular pipelines.
- A pipeline with a GGUF denoiser and fused LoRAs. Runtime LoRAs are supported.
- A pipeline from [Apply ControlNet](ControlNetDiffusionPipelineBuilderNode.md). Save the base pipeline and add ControlNet again after loading.

### file_path

Where to write. The label is **File Path** in Config Only, with a default of `{project_dir}/config.yaml`, and **Output Folder** in Full Pipeline, with a default of `{project_dir}/baked-pipeline`. `{project_dir}` is the project directory, and relative paths resolve against it.

Full Pipeline writes a `baked-config.yaml` file inside the folder. Select that file in [Load Pipeline](LoadPipelineNode.md).

## Tips

- A Full Pipeline save keeps the pipeline as it was built. To change a fused LoRA or the quantization, save again.
- Runtime LoRA files in a Full Pipeline save need unique file names, because they share one `loras` folder.

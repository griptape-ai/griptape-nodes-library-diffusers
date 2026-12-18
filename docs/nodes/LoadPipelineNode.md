---
description: Loads a pipeline from a saved recipe or from a Full Pipeline folder.
when_to_use: Use it instead of Build Pipeline to reuse a pipeline you saved with Save Pipeline.
---

![Load Pipeline](../assets/nodes/load-pipeline.png)

Select a file written by [Save Pipeline](SavePipelineNode.md). The node loads it as soon as you choose the path, and you can wire its `pipeline` output wherever you would wire [Build Pipeline](LatentDiffusionPipelineBuilderNode.md).

## Where it fits

```text
Save Pipeline → [Load Pipeline] → Generate Latent → Convert Latent to Media
```

## Parameters

### file_path

A Config Only recipe, or the `baked-config.yaml` file inside a Full Pipeline folder. Relative paths resolve against the project directory, and only `.yaml` files can be chosen.

A recipe rebuilds the pipeline from the recorded model, LoRAs and quantization, the same work as Build Pipeline. The model and LoRA files must be available on this machine, and the run lists any that are missing.

A Full Pipeline loads the saved weights as written. It does not fuse LoRAs or quantize again, and it attaches the runtime LoRAs saved in its folder with their saved strengths. Select `baked-config.yaml`, not the folder.

### memory_optimization_strategy

**Automatic** hides the individual memory settings and lets the node choose suitable ones. **Manual** shows them.

### attention_slicing

Replaces the saved setting. Processes attention in slices to lower peak graphics card memory, at a small cost in speed.

### vae_slicing

Replaces the saved setting. Decodes one slice at a time to lower peak graphics card memory.

### vae_tiling

Replaces the saved setting. Decodes large images or video frames in tiles to lower peak graphics card memory.

### transformer_layerwise_casting

Replaces the saved setting. Stores eligible layers of the main model at lower precision and converts the active layer as it runs.

### cpu_offload_strategy

Replaces the saved setting. **Model** moves whole parts of the model to your computer's main memory when idle. **Sequential** does it in finer steps and is slower.

A setting you change is marked as overriding the recipe, and **Use Recipe Optimization Settings** appears to clear every override. The quantization saved with the pipeline is kept and cannot be changed here.

## Tips

- After you save over the same path again, run Load Pipeline so connected nodes pick up the new contents.

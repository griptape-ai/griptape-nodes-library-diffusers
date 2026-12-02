---
description: The start of a preconfigured Diffusion workflow. It carries the same linked provider, pipeline type and model dropdowns as Build Pipeline.
when_to_use: Use it instead of Start Flow when you author a workflow that a preconfigured node will wrap, so the node can offer model selection.
---

## When to use it

This node marks where a workflow starts, like Start Flow, and passes values into it. It also carries the three linked dropdowns from [Build Pipeline](LatentDiffusionPipelineBuilderNode.md): `provider`, `pipeline_type` and `model`. When the selected model isn't downloaded yet, a button opens Model Manager to download it. The library marks it as an Alpha node.

Use it when you author a workflow for a preconfigured node, such as Text to Image Dynamic. That node offers the same dropdowns and passes your selection in here.

Connect `provider`, `pipeline_type` and `model` to the inputs of the same names on Build Pipeline. Add the other inputs your workflow needs, such as `prompt` or `seed`, with the add-parameter button, as you would on Start Flow.

This node lists every provider and pipeline type, so any selection the wrapping node makes is valid here.

## Where it fits

```text
[Start Diffusion Flow] → Build Pipeline → Create Noise Latent → Generate Latent → Decode Media → End Flow
```

## Parameters

### provider

The model family. Changing it resets `pipeline_type` to the family's first type.

### pipeline_type

The pipeline variant within the provider. Changing it swaps the `model` list, and a connection from `model` stays in place.

### model

The checkpoint to load. See [Hugging Face and Diffusers](../guides/hugging-face-and-diffusers.md).

---
description: Save a pipeline as a small recipe file, load it straight back, and make an image with the loaded copy.
when_to_use: Use it to see how Save Pipeline and Load Pipeline work together, or as a starting point for reusing one pipeline setup across several workflows.
---

This workflow builds a pipeline, saves it as a recipe, loads the recipe back and makes an image with it. A pipeline is a loaded model together with its supporting parts. A recipe is a small text file that records how to rebuild one: the model, any LoRAs and the memory settings. It does not contain the model itself. The template uses Stable Diffusion XL and the prompt "A cinematic portrait of a robot in a sunlit workshop".

Once you have a recipe, you can start other workflows from [Load Pipeline](../nodes/LoadPipelineNode.md) and skip setting up the model again.

## What it connects

1. [Build Pipeline](../nodes/LatentDiffusionPipelineBuilderNode.md) sets up the model.
1. [Save Pipeline](../nodes/SavePipelineNode.md) writes the recipe to `pipeline-recipes/base.yaml` in your project folder. Its Config Only mode is on.
1. [Load Pipeline](../nodes/LoadPipelineNode.md) runs after the save finishes and reads the recipe back. Its output replaces Build Pipeline for the rest of the workflow.
1. [Create Empty Latent](../nodes/EmptyLatentNode.md) sets the image size. It makes a blank [latent](../guides/what-is-a-latent.md), the compressed form of an image that the model works in.
1. [Generate Latent](../nodes/DiffusionPipelineGenerateLatentNode.md) reads the prompt and runs 20 steps. Add Noise is on, so it adds the noise to the blank latent first. The seed that matters is the one on this node. See [When noise is added](../guides/what-is-a-latent.md#when-noise-is-added).
1. [Decode Media](../nodes/VaeDecodeNode.md) turns the result into an image you can see.

## Steps

1. Open the **SavePipelineConfig** template from the workflow templates. If Build Pipeline shows an **Open Model Manager to Download** button, click it and wait for the download to finish. The workflow does not run until the model is downloaded.
1. Type your prompt on Generate Latent.
1. Run the workflow. Save Pipeline writes the recipe first, then Load Pipeline reads it and the image is made from the loaded copy.

## Defaults

- Model: Stable Diffusion XL (`stabilityai/stable-diffusion-xl-base-1.0`).
- Save mode: Config Only, written to `pipeline-recipes/base.yaml`.
- Memory optimization: Automatic.
- Size: 512 x 512.
- Steps: 20.
- Guidance scale: 7.5.
- Seed: 42.

## Tips

- Load Pipeline loads the recipe as soon as you choose its path, so you can use it in another workflow without running Save Pipeline again. Delete Build Pipeline and Save Pipeline from that workflow if you only need the loaded copy.
- A recipe rebuilds the model each time, so the model and any LoRA files must be on the machine that loads it. If something is missing, Load Pipeline lists what it could not find.
- To keep the built weights as well, switch `save_mode` on Save Pipeline to Full Pipeline. It then writes a folder, and Load Pipeline needs the `baked-config.yaml` file inside it. See [save_mode](../nodes/SavePipelineNode.md#save_mode).
- The memory settings on Load Pipeline replace the ones saved in the recipe. See [Load Pipeline](../nodes/LoadPipelineNode.md).
- To try another model, set `provider`, then `pipeline_type`, then `model` on Build Pipeline, in that order. Changing `provider` resets `pipeline_type` and the model settings.

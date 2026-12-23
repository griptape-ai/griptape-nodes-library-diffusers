---
description: Makes the image or video by cleaning noise out of a starting latent step by step, and returns a latent, for images or video depending on the pipeline.
when_to_use: Use it for the main generation step of a workflow, including text-to-image, image-to-image, inpainting (redrawing a masked area), masked denoising and multi-stage refinement.
---

## When to use it

This is the node that makes the image or the video. It starts from a [latent](../guides/what-is-a-latent.md), the compressed form of an image or video that the model works on, and cleans noise out of it over many steps until an image or video emerges. Connect a pipeline (the loaded model) and a starting latent, write your prompt, and run. Masked denoising repaints only part of an image. A mask works like a matte and limits where the model may change pixels. The output is a latent, so pass it to [Decode Media](VaeDecodeNode.md) to get an image or video.

The settings below the inputs depend on the connected pipeline. They appear when you connect it and change if you swap it for another one. If you swap the pipeline, wires to settings that still exist on the new pipeline stay connected.

Some models add inputs or change defaults. Those are listed in [Generate Latent by model](../guides/generate-latent-by-model.md).

## What it needs

- A pipeline from [Build Pipeline](LatentDiffusionPipelineBuilderNode.md), [Apply ControlNet](ControlNetDiffusionPipelineBuilderNode.md) or [Apply Runtime LoRA](LoraActivationPipelineNode.md).
- A starting latent. Width, height and frame count come from this latent, so set them on [Create Empty Latent](EmptyLatentNode.md) or whichever node makes it.

## Where it fits

```text
[Build Pipeline] → [Create Empty Latent] → [Generate Latent] → [Decode Media]
```

## Preview

![Generate Latent node with a pipeline, a starting latent, prompt settings and a latent output](../assets/nodes/generate-media-latents.png)

## Example

You are building a clean plate. Run Generate Latent from an empty latent for the first pass, then feed its output into a second Generate Latent with `add_noise` on and `start_step` at 10 (with the default 20 steps) to refine the result. The second pass keeps the layout of the first.

## Parameters

### input_latent

The starting latent. What you connect sets the mode:

- An empty latent from [Create Empty Latent](EmptyLatentNode.md): text-to-image or text-to-video. This is the usual starting point. Keep `add_noise` on.
- A noise latent from [Create Noise Latent](NoiseLatentNode.md): the same, but the noise already exists, so turn `add_noise` off. Use it to fix the seed on the latent.
- An encoded image or a previous Generate Latent output: image-to-image or refinement. Keep `add_noise` on to blend noise into it.
- The output of [Encode Masked Media](VaeMaskEncodeNode.md): inpainting. The node switches to the inpaint pipeline, uses the strength from that node and hides `add_noise` and `ignore_input_seed`. Pipelines without an inpaint variant, such as the video pipelines, `Flux2Pipeline` and Flux3, stop the run with a message.
- The output of [Set Latent Mask](SetLatentMaskNode.md): masked denoising. See [Masked denoising](../guides/rework-an-existing-image-or-video.md#masked-denoising).

### controlnet_parameters

Appears when the pipeline came from Apply ControlNet. Connect the `controlnet_parameters` output of that node. The run stops with a message if it is missing.

### additional_parameters

Optional extra settings passed on to the pipeline, such as conditioning from a media conditioning node. Depending on the connected pipeline, its reference input can also accept raw image or video artifacts; MiniMax-H3 ref2va also accepts raw audio artifacts directly, alongside Set Reference Media output.

### prompt

What to generate.

### negative_prompt

What to steer away from. Only pipelines that support it show it.

### guidance_scale

How closely the result follows the prompt. Higher values follow it more strongly. Some pipelines use `true_cfg_scale` instead, and some have no guidance setting.

### num_inference_steps

The length of the denoising schedule. It defaults to 20 unless the model sets its own value. See the model guide for LTX2, Flux3 and WAN Animate 2.

### seed

The same seed with the same settings gives the same result. The default is 42. This seed is used when the input latent carries no random state of its own. A latent from Create Empty Latent carries none, so the seed set here decides the noise. A latent from Create Noise Latent or from another Generate Latent usually does carry one, so the seed set there applies instead. To use this seed anyway, turn on `ignore_input_seed` and keep `add_noise` on.

### randomize_seed

Off by default. When on, a new random seed is chosen at the start of each run and written to `seed`. It has no effect when the input latent carries its own random state, unless `ignore_input_seed` is on.

### ignore_input_seed

Off by default. When off, a Generate Latent that follows another one continues its random sequence, so the whole chain repeats from the first seed. When on, this node starts from its own `seed` instead. Use it to keep the first pass and try different noise in the second.

Keep `add_noise` on with it. With `add_noise` off, most models draw no new noise, so changing the seed has no effect.

Give this node a different seed from the first one. With the same seed and size, it adds the same noise the first pass started from. Hidden for inpainting, which always uses the seed on this node.

### add_noise

On by default. When on, the input latent is blended with noise before denoising. A higher `start_step` adds less noise and keeps more of the input. A `start_step` of 0 adds the most noise and mostly ignores the input.

Keep it on when the input is an empty latent, an encoded image or a masked latent from Set Latent Mask. Turn it off when the input is already noise, such as a latent from Create Noise Latent. With it off, denoising starts from the input as it is.

### start_step

The step to begin from, counting from 0. The default is 0. Use a higher value to continue from a partly denoised latent, or to keep more of an encoded image. It must be less than `num_inference_steps`, and less than `end_step` unless `end_step` is -1. The run stops with a message otherwise.

### end_step

The step to stop at, counting from 0. The default is -1, which runs to the end. It cannot be greater than `num_inference_steps`. A lower value leaves the latent partly noised for a later stage. Chain two Generate Latent nodes, for example steps 0 to 10 and then 10 to 20, for multi-stage refinement.

### return_fully_denoised

Off by default. When on, the last step aims at a fully clean latent, so stopping early with `end_step` still gives a denoised result. The step count does not change. MiniMax-H3 and WAN Animate 2 stop the run with a message when it is on. A scheduler with no sigmas ignores it. See the model guide.

### preview_image

Live images of the intermediate steps. It fills only when **Enable Image Preview Intermediates** is on in Settings, in the Modular Diffusion Library section. That setting is off by default and slows each run.

### output_latent

The denoised latent.

### logs

Timing for each step.

## Tips

- To get variations of one image, run steps 0 to 10 with `return_fully_denoised` on, then feed the result into a second Generate Latent with `add_noise` on, `start_step` at 10 and `ignore_input_seed` on. Change the seed on the second node for each variation. A lower `start_step` changes more of the image.
- Cancel stops the run after the current step.

## See also

- [Generate Latent by model](../guides/generate-latent-by-model.md)
- [Build Pipeline](LatentDiffusionPipelineBuilderNode.md)
- [Create Noise Latent](NoiseLatentNode.md), [Encode Media](VaeEncodeNode.md) and [Encode Masked Media](VaeMaskEncodeNode.md)
- [Decode Media](VaeDecodeNode.md)

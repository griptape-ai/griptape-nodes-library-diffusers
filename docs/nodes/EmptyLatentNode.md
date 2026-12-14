---
description: Creates the starting latent for text-to-image and text-to-video, sized for the connected pipeline. The latent is blank, and Generate Latent adds the noise.
when_to_use: Use it to start a generation from a prompt alone, or as a blank base to paste other latents onto. Use Create Noise Latent when you want the seed set on the latent.
---

## When to use it

This node sets the size of what you are about to make. It makes a [latent](../guides/what-is-a-latent.md) sized to fit the connected pipeline. A latent is the compressed form of an image or video that the model works on. Here every value is zero, so it holds no picture and no noise.

Use it when you are generating from a prompt alone. [Generate Latent](DiffusionPipelineGenerateLatentNode.md) has `add_noise` on by default, so it adds the noise to this blank latent and then cleans it up into your image or video. The seed is set on Generate Latent, not here.

It also works as a blank base that [Composite Latents with Mask](LatentCompositeMaskNode.md) pastes other latents onto. To make the noise here instead, use [Create Noise Latent](NoiseLatentNode.md).

## Where it fits

```text
Build Pipeline → [Create Empty Latent] → Generate Latent → Decode Media
```

## What it needs

- A pipeline from [Build Pipeline](LatentDiffusionPipelineBuilderNode.md). It decides the latent shape and whether `num_frames` is shown.
- Width, height and frame count that suit the model (see below). By default a value that does not fit stops the run with a message that gives a suggested value, which is normally the next valid size up.
- To fix such values automatically with a warning, turn on **Auto Resize** under Library Settings > Diffusion Library.
- `add_noise` on in Generate Latent, which is the default. A latent of zeros has nothing to denoise from.

![Create Empty Latent](../assets/nodes/create-empty-latents.png)

## Parameters

### pipeline

The pipeline from Build Pipeline. Required: the run stops with a message if it is not connected. It sets the latent shape and whether `num_frames` is shown.

### width

Width in pixels. The default is 1024. It must be at least 1. Some pipelines need a width that is a multiple of a set number. If yours does and the width does not fit, the run stops with a message. Turn on **Auto Resize** under Library Settings > Diffusion Library to round it up automatically.

### height

Height in pixels. The default is 1024. It must be at least 1. Some pipelines need a height that is a multiple of a set number. If yours does and the height does not fit, the run stops with a message. Turn on **Auto Resize** under Library Settings > Diffusion Library to round it up automatically.

### num_frames

Video pipelines only. The number of frames, default 41. It must be at least 1, and some pipelines need specific counts, which Auto Resize also adjusts. Image pipelines hide this setting.

### output_latent

A latent of zeros. There is no seed here, because Generate Latent adds the noise and uses its own `seed`.

## What changes by pipeline

- **Most image models.** Width and height must be multiples of the model's size step, which is 8 or 16 depending on the model. Flux3 needs multiples of 16.
- **Flux2 Klein and Flux2 Dev.** Sizes must be multiples of 32 and the image cannot be larger than 1024x1024 in area. Larger sizes are scaled down and rounded down, so the suggested value is smaller than what you typed.
- **Qwen Image 2.1 and Qwen Image 2.1 Turbo.** Width and height must be multiples of 32. The model was trained on seven sizes: 2048x2048 (1:1), 2400x1792 (4:3), 1792x2400 (3:4), 2528x1696 (3:2), 1696x2528 (2:3), 2752x1536 (16:9) and 1536x2752 (9:16). Any other multiple of 32 still runs. The node shows a warning that names the closest listed size, and quality may drop.
- **Qwen Edit.** Only sizes of about one megapixel (1024x1024 in area) at your aspect ratio are accepted. Any other size gets a suggested value with that area.
- **HunyuanVideo 1.5 Image-to-Video.** Width and height are resized to the sizes the model supports. Frame count follows the usual rule.
- **WAN Animate 2.** This node sets the size and length of the result. Generate Latent has no size settings, and it stretches the character image and every driving-video frame to this `width` by `height`, so match the character image's aspect ratio. Width and height must be multiples of 16, and `num_frames` must be 4N + 1, such as 81. Keep `start_step` at 0 on Generate Latent.
- **MiniMax-H3.** This node sets the size and length, and the defaults do not work. Use a 768-pixel short edge, such as 1344x768 for 16:9, or 960x544. Width and height must be multiples of 32, the area at most 1,032,192 pixels, and the aspect ratio between 1:4 and 4:1. `num_frames` must be between 124 and 345 and fit the form 17 x n + 5. That is 5 to 15 seconds at 24 fps. Keep `start_step` at 0 on Generate Latent, which creates the soundtrack along with the video.

## Tips

- Width, height and frame count must be a non-zero positive whole number. Zero or negative values stop the run with a message.
- Change the seed on Generate Latent, not here, to get a different result from the same prompt.
- If you connect Create Noise Latent to Generate Latent instead, turn `add_noise` off. It is already noise.

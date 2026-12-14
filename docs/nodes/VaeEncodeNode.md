---
description: Turns an image or video into a latent with the pipeline's VAE, ready for Generate Latent to rework.
when_to_use: Use it when you want to start a generation from an existing frame or video, such as restyling a plate or reworking a shot.
---

## When to use it

This node converts an image or video into the form the model works on, a [latent](../guides/what-is-a-latent.md). It does this with the pipeline's [VAE](../guides/what-is-a-vae.md), the part of the model that converts between images and latents.

You have an image or a video and want the model to rework it instead of starting from noise. Encode it here, then connect the latent to [Generate Latent](DiffusionPipelineGenerateLatentNode.md) with `add_noise` on. The input changes with the pipeline. Image models take an image, video models take a video.

To start from nothing, use [Create Empty Latent](EmptyLatentNode.md). To repaint only part of a frame, use [Encode Masked Media](VaeMaskEncodeNode.md).

## Where it fits

```text
Load Image → [Encode Media] → Generate Latent → Decode Media
```

## What it needs

- A pipeline. Required. It decides whether the node takes an image or a video. When the pipeline type changes between image and video, the input is replaced, so reconnect your media.
- The media itself. Without it the run stops with a message.
- A size the model accepts. Most models need width and height in multiples of 8 or 16. Video models also need `frames - 1` to divide evenly by the model's temporal compression. By default a media size that does not fit stops the run with a message that gives suggested values. Turn on **Auto Resize** under Library Settings > Diffusion Library to resize images and videos to the suggested width and height automatically, with a warning in the log. Auto Resize does not change a video's frame count, except for MiniMax-H3 (see below), so trim the video to a valid length yourself.

![Encode Media](../assets/nodes/encode-media.png)

## Example

To restyle a plate while keeping its layout:

1. Load the plate and connect it to `input_image`.
1. Run Encode Media, then Generate Latent with `add_noise` on.
1. Choose `start_step` on Generate Latent to set how much of the plate survives. With 20 steps, `start_step` 0 ignores the plate, 10 blends it half and half, and 18 stays very close to it.

The strength is 1 minus `start_step` divided by `num_inference_steps`, which is the share of the steps that run.

## Parameters

### pipeline

The pipeline whose VAE does the encoding.

### input_image

For image pipelines. The source image.

### input_video

For video pipelines. The source video.

### output_latent

The encoded latent, normalized and unpacked, so the latent math and composite nodes work on it directly. It has the same layout as the output of Create Noise Latent for the same pipeline.

## What changes by model

- **WAN Animate 2.** Video only. The video becomes a latent. Width and height must be multiples of 16 and the frame count must be 4N + 1. Auto Resize fixes width and height only, so trim the video to 4N + 1 frames yourself. An image stops the run with a message, because the character image is not encoded. Connect it to `image` on Generate Latent. The latent cannot be re-noised for Video-to-Video. With `add_noise` on, WAN Animate 2 accepts only a `start_step` of 0, which ignores the encoded video and starts from fresh noise.
- **MiniMax-H3.** Video only. The video becomes a video latent, and its sound track becomes an audio latent carried with it. The video is treated as 24 fps and must be 124 to 345 frames long in the form 17 x n + 5. Outside that, the run stops unless **Auto Resize** is on. With Auto Resize on, a shorter video is padded by repeating its last frame, and a longer one is cut at the limit. A video with no sound can start at step 0 and gets a new sound track. A later `start_step` needs the sound track.
- **Qwen Image 2.1 and Qwen Image 2.1 Turbo.** Image only. The model reads four channels, so an RGBA image keeps its alpha and an RGB image gets a fully opaque one. Width and height must be multiples of 32. With **Auto Resize** off, a size that does not fit stops the run with a message that gives the sizes it needs.
- **Flux3.** Image only. The latent carries crop information so Decode Media can restore the image's bounds.
- **Other video models.** If the video's frame rate differs from the model's, the frames are encoded as they are, without resampling, and a warning is logged.

## See also

- [Encode Masked Media](VaeMaskEncodeNode.md) is the inpainting variant.
- [Decode Media](VaeDecodeNode.md) is the reverse step.

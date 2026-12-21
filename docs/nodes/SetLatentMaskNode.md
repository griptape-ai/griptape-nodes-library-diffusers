---
description: Bundles an encoded image or video with a mask so only the selected areas are redone when the model generates.
when_to_use: Use it when you want to repaint part of an image or video, such as a clean-up patch or a replaced prop, and keep the rest close to the original.
---

## When to use it

This node tells the model which parts of an image or video to redo and which to keep. It bundles an encoded latent with a mask. A latent is the compressed form of an image or video that the model works on.

You have an encoded image or video and a mask that marks what to change. White is redone, black is kept, and gray is redone partially. Connect `output_latent` to [Generate Latent](DiffusionPipelineGenerateLatentNode.md) with `add_noise` on. Only the masked areas are regenerated. This is differential diffusion. It does not switch the model to a separate inpainting pipeline.

## Where it fits

```text
Encode Media ─────────┐
                      ├─→ [Set Latent Mask] ──→ Generate Latent (add_noise on) → Decode Media
Paint Mask ───────────┘
```

## What it needs

- A 4-D image latent or a 5-D video latent from [Encode Media](VaeEncodeNode.md). A video mask requires a 5-D video latent.
- A mask image or video. An image mask repeats on every frame; a video mask changes over time. Video-mask frames are resized to the video, then matched to the shorter video timeline the model uses. The first mask frame stays with the first video frame; later groups of mask frames are averaged together. If the mask is too long, extra frames at the end are dropped; if it is too short, its last frame is repeated.
- A pipeline that supports masked denoising: Flux.1 (including Kontext), Flux2, Flux3, Qwen-Image, Qwen-Image-Edit, Stable Diffusion 3, SDXL, Z-Image, LTX, LTX2, and WAN Text-to-Video. Flux Fill, Hunyuan Video, MiniMax-H3, WAN Image-to-Video, WAN Animate, WAN Animate 2 and WAN VACE do not support this masked-denoising path. LTX2’s image/video media conditions and IC-LoRA variants can be combined with masked denoising, but its HDR LoRA cannot. The image/video media conditions of LTX cannot.
- A scheduler of order 1 on the pipeline. Other schedulers stop the run with a message.
- The latent connected to Generate Latent must have the same size as the one you gave this node.

![Set Latent Mask](../assets/nodes/set-latent-mask.png)

## Parameters

### input_latent

The latent to repaint. An image latent accepts either mask type. A video mask requires a video latent; an image mask repeats over every frame.

### mask

The image or video mask. White is fully selected, black is not selected, and gray is partial. The mask is resized to the latent’s spatial size. For video masks, the first mask frame controls the first video frame; later groups of mask frames are averaged to match the latent’s time axis. If the frame counts do not line up, extra frames at the end are dropped or the last frame is repeated. The `output_mask` preview shows the first processed frame of a video mask.

### channel

The channel of the mask image to read: `red` (default), `green`, `blue` or `alpha`. A grayscale image is used as it is. `alpha` on an image with no alpha channel reads the red channel instead.

### invert_mask

Swaps selected and unselected areas. Off by default.

### grow_shrink

Changes the mask size in pixels, from -100 to 100. Positive values shrink the mask. Negative values grow it. Default 0.

### blur_mask

Softens the mask edge, from 0 to 100. Default 0.

The options apply in this order: grow or shrink, then invert, then blur.

### output_mask

The mask after the channel, grow or shrink, invert and blur options. It updates on every run, so you can check what the model will use.

### output_latent

The input latent together with the processed mask. It is kept in the running session and cannot be saved with the workflow. Connect it to Generate Latent.

## Tips

- For the whole process, including which models support it, see [Rework an existing image or video](../guides/rework-an-existing-image-or-video.md#masked-denoising).
- On Generate Latent, turn `add_noise` on. Without it, denoising starts from the clean source image instead of from noise.
- Paint white where you want a change. Gray gives a partial change.

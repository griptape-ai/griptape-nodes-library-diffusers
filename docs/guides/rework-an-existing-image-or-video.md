---
title: Rework an existing image or video
description: Start a generation from your own image or video instead of random noise, and optionally repaint only part of it.
---

Normally the model starts from random noise. Here you start from your own image or video. The model changes it to match your prompt. You choose how much of the original stays.

## How it works

[Encode Media](../nodes/VaeEncodeNode.md) turns your image or video into a [latent](what-is-a-latent.md). In [Generate Latent](../nodes/DiffusionPipelineGenerateLatentNode.md), turn Add Noise on and set a Start Step. Add Noise mixes noise into your latent. Start Step decides how much. A higher Start Step adds less noise, so more of the original survives. See [When noise is added](what-is-a-latent.md#when-noise-is-added).

## Image to image

Use the [Image2Image workflow](../workflows/Image2Image.md). It loads an image, encodes it with Encode Media, and repaints it from a prompt.

## Video to video

Encode a video with Encode Media and turn Add Noise on. These models support it:

- LTX2.
- MiniMax-H3. A Start Step above 0 needs a latent that carries audio. That is the output of an earlier MiniMax-H3 run, or an encoded video with an audio track. Otherwise the run stops with a message.
- HunyuanVideo. It takes a video, not a single image.

WAN Animate 2 does not support Add Noise and stops with a message. A model that cannot add noise to an existing latent stops the run the same way. See [Generate Latent by model](generate-latent-by-model.md) for the details of each model.

## Masked denoising

Masked denoising repaints only part of an image or video, like using a matte to limit a change. [Set Latent Mask](../nodes/SetLatentMaskNode.md) bundles your encoded image or video with a mask. The mask is applied at every step. White is repainted and black is kept. Gray is repainted partly: the lighter the gray, the more the area changes.

Connect the result to Generate Latent. Set Add Noise to on, or denoising starts from the clean source image. Use Start Step to choose how much of the original stays. Set it to 0 to redo the white areas fully.

Masked denoising works on supported image models and on LTX, LTX2 and WAN Text-to-Video. A video mask changes over time; a single image mask repeats on every frame. Video-mask frames are resized to the source video's pixel dimensions, then mapped onto the latent's time axis. The first frame keeps its own latent frame, and each following group of frames is averaged into one latent frame. Extra trailing frames are dropped, and a short mask is padded with its last frame. Set Latent Mask must be given an encoded latent. LTX2’s image/video media conditions and IC-LoRA variants can be combined with masked denoising, but its HDR LoRA cannot. The image/video media conditions of LTX cannot. Flux Fill, Hunyuan Video, MiniMax-H3, WAN Image-to-Video, WAN Animate, WAN Animate 2 and WAN VACE do not support this masked-denoising path.

Use a standard scheduler. A few unusual schedulers are refused, and the error names the one that caused it.

## Inpainting

To repaint a masked area with a mask you paint yourself, use the [Inpainting workflow](../workflows/Inpainting.md). It uses [Encode Masked Media](../nodes/VaeMaskEncodeNode.md), which prepares the noise itself.

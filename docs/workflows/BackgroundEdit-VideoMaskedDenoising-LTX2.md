---
description: Change the background of a video without touching your subject. Paint a mask over the area to rework, describe what you want instead, and LTX-2.5 regenerates only that region while the rest of the video stays as filmed.
when_to_use: Use it when you want to redo part of a video, such as a background, a sky, a costume or a prop, and keep the rest of the shot close to the original. Swap the mask video and the prompt to adapt it to other shots.
---

This workflow changes the background behind a husky sitting on grass. The dog stays as filmed. The lawn behind it becomes a snowy winter scene lit by warm golden-hour sunlight.

It does this with masked denoising. You give the workflow your video and a second video that marks which areas to redo. The model regenerates only those areas. Everything else is kept. A video mask can change from frame to frame, so it can follow a moving subject. See [Masked denoising](../guides/rework-an-existing-image-or-video.md#masked-denoising) for how it works.

The sample files are a 720 x 720 clip of about 5 seconds at 24 FPS, a mask video of the same length, and a reference image that guides the look of the new background. The model is LTX-2.5 Full (SFT).

## What it connects

1. [Build Pipeline](../nodes/LatentDiffusionPipelineBuilderNode.md) loads LTX-2.5 Full (SFT) from `Lightricks/LTX-2.5-Diffusers` with no quantization.
1. Load Video (the first one) loads the source clip.
1. [Encode Media](../nodes/VaeEncodeNode.md) turns the source clip into a [latent](../guides/what-is-a-latent.md), the compressed form the model works in.
1. Load Video (the second one) loads the mask video.
1. [Set Latent Mask](../nodes/SetLatentMaskNode.md) attaches the mask video to the encoded clip. It reads the red channel, inverts the mask, shrinks it by 15 and blurs it by 5.
1. Text Input supplies the prompt.
1. Load Image loads a reference image and feeds it to Generate Latent as a media condition.
1. [Generate Latent](../nodes/DiffusionPipelineGenerateLatentNode.md) denoises the masked latent with the prompt, the negative prompt and the reference image.
1. [Decode Media](../nodes/VaeDecodeNode.md) turns the result into a video at 24 FPS.
1. Compare Videos shows the result next to the source clip.

## Steps

1. Open the **BackgroundEdit-VideoMaskedDenoising-LTX2** template from the workflow templates. If Build Pipeline shows an **Open Model Manager to Download** button, click it and wait for the download to finish. The workflow does not run until the model is downloaded.
1. Load your clip in the first Load Video node.
1. Load your mask video in the second Load Video node. Paint it so the area you want to redo and the area you want to keep are clearly separated. White is redone and black is kept, unless Invert Mask is on.
1. Describe the area you want to change in the Text Input node. The sample prompt describes only the new background: *"A lawn with patches of snow. Warm golden-hour sunlight from the left casts a soft rim light on the snow. Winter background, sharp focus, natural outdoor."*
1. Load a reference image in Load Image, or clear it. It shows the model the look you want for the changed area, so use an image that matches your prompt.
1. Run the workflow. The result appears in Decode Media and in Compare Videos.

## Defaults

- Model: LTX-2.5 Full (SFT), `Lightricks/LTX-2.5-Diffusers`, with no quantization.
- Memory: Manual strategy, VAE slicing on, VAE tiling on, model-level CPU offload.
- Mask: red channel, inverted, grow or shrink 15.0, blur 5.0.
- Negative prompt: *"deformed, disfigured, bad anatomy, extra limbs, missing limbs, disconnected limbs, mutated, cross-eyed, blurry, out of focus"*.
- Reference media: one reference image on Generate Latent.
- Add Noise: on.
- Start step: 0. End step: -1.
- Steps: 40.
- Guidance Scale: 5.0. Audio Guidance Scale: 7.0.
- STG Scale: 1.0. Modality Scale: 3.0. Guidance Rescale: 0.7.
- Seed: 42, with Randomize Seed off.
- Decode Media FPS: 24.

## Tips

- Masked denoising needs Add Noise on. Without it, denoising starts from the clean source video instead of from noise.
- Invert Mask is on in this template, so it swaps which areas are redone and which are kept. If your mask is painted the other way, turn Invert Mask off on Set Latent Mask. The `output_mask` preview on Set Latent Mask shows the mask the model will use.
- A positive grow or shrink value shrinks the mask. Negative values grow it. Blur softens the edge so the changed area blends into the kept area.
- A start step of 0 redoes the selected areas fully. A higher start step keeps more of the original.
- A video mask follows the frames of your clip. If the mask is longer than the clip, the extra frames are dropped. If it is shorter, its last frame is repeated.
- With LTX-2, masked denoising works together with reference media on Generate Latent and with IC-LoRA variants. It cannot be combined with the HDR IC-LoRA.
- To change something other than the background, such as a costume, a prop or the sky, paint a mask over that area and describe the replacement in the prompt.
- For how pipelines load and reuse a model, see [How pipelines work](../guides/how-pipelines-work.md).

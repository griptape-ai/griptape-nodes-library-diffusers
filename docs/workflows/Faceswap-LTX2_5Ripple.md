---
description: Replace a character's face or head in video using LTX-2.5 and the Ripple LoRA, while preserving the original motion. The same technique extends to other video edits, like wardrobe, background, and lighting changes, aging or de-aging a character etc.
when_to_use: Use this when you want to swap a character's face or head in a video with a reference image, keeping the original motion and body positioning intact.
---

This workflow performs **face replacement** in video using the LTX-2.5 diffusion model combined with the WeppeNerd Ripple LoRA. The Ripple LoRA is trained to preserve motion dynamics while applying the an effect accross all frames. This workflow is specifically, swapping in a new face from a reference image, so the character's body movement, pose, and camera angles stay exactly as they were in the source video.

Face replacement is the primary use case this template is set up for, but it isn't the only thing the Ripple LoRA can do. The same underlying technique — describe the change in the prompt, supply a reference image, and let the LoRA redraw only that part of the frame while leaving motion untouched — also works for other compositing-style edits, such as changing a character's wardrobe, swapping out the background, or adjusting the lighting of a shot. Start from this template and change the prompt and reference image to adapt it to those cases.

## What it connects

1. Load Image (named Target Frame) loads your **edited first frame**.
1. Load Video (named Input Video) loads the source clip.
1. Trim Video drops the source's first frame and keeps frames 1 to 56.
1. Create Video from Frames turns the target frame into a 1-frame video at 24 FPS.
1. Concatenate Videos places the target frame in front of the trimmed clip. The result is a 57-frame reference video whose first frame is your edit.
1. [Load Component](../nodes/LoadComponent.md) loads the Q4 GGUF transformer.
1. [Build Pipeline](../nodes/LatentDiffusionPipelineBuilderNode.md) loads LTX-2.5 with INT4 quantization and the GGUF transformer.
1. [Load LoRA](../nodes/LoadLora.md) loads the Ripple LoRA at weight 1.25.
1. [Apply Runtime LoRA](../nodes/LoraActivationPipelineNode.md) applies the LoRA to the pipeline.
1. [Create Empty Latent](../nodes/EmptyLatentNode.md) creates a blank [latent](../guides/what-is-a-latent.md) of 1024×576 and 57 frames.
1. Text Input supplies the prompt.
1. [Generate Latent](../nodes/DiffusionPipelineGenerateLatentNode.md) diffuses the video, using the reference video as the IC-LoRA reference.
1. [Decode Media](../nodes/VaeDecodeNode.md) converts the latent back into frames and an MP4 at 24 FPS.
1. Compare Videos shows the result next to the input video.

## Steps

1. Open the **Faceswap-LTX2.5Ripple** template from workflow templates.
1. Download the Ripple LoRA from `WepeNerd/LTX-Ripple` on Hugging Face and save it as `workflows/assets/lora/LTX25_Ripple_v11.safetensors`. Download the Q4 GGUF transformer from `unsloth/LTX-2.5-GGUF` and save it as `workflows/assets/models/ltx25/ltx-2.5-22b-dev-Q4_0.gguf`. The LoRA and GGUF are not shipped with the library.
1. Download `Lightricks/LTX-2.5-Diffusers` from Build Pipeline using its **Open Model Manager to Download** button.
1. Load your **source video** in the Input Video node.
1. Edit the first frame of that video in an image editor or with an image editing model, and load the result in the Target Frame node.
1. Enter your **prompt** in the Text Input node. Describe the change and what to keep. Example: *"replace the character's head with the head of the first frame, keep the motion the exact same and do not edit anything else about the video"*.
1. Adjust the generation parameters on Generate Latent if you want to.
1. Run the workflow. The result appears in Decode Media and in Compare Videos.

## Defaults

- **Model**: `Lightricks/LTX-2.5-Diffusers` with INT4 quantization and a Q4 GGUF transformer.
- **LoRA**: WepeNerd Ripple v11 at weight 1.25, applied with Apply Runtime LoRA.
- **Size**: 1024×576, 57 frames, 24 FPS.
- **Steps**: 20.
- **Guidance Scale** (video): 3.0.
- **Audio Guidance Scale**: 7.0.
- **Seed**: 42.
- **FPS**: 24 frames per second.
- **Optimization**: Manual strategy with VAE slicing/tiling, model-level CPU offload and INT4 quantization.

## Tips

- **Reference Image Quality**: Use a clear, frontal face photo for face/head swaps. Profile or tilted angles may not swap as smoothly.
- **Prompt Precision**: Be explicit about what to change and what to leave alone. The default prompt works well for a straightforward head swap — adjust the wording to match your reference image.
- **Memory Efficiency**: INT4 quantization reduces VRAM from ~80GB (FP16) to ~20GB. VAE tiling prevents out-of-memory errors on long videos.
- **LoRA weight**: The template uses 1.25, which has been tested with it. The LoRA's model card suggests 1.35. Raise the weight if the change looks too subtle, or lower it if parts of the video that should stay the same are changing.
- **Source video**: It should be 24 FPS, 1024×576 and at least 58 frames. The workflow does not resize it.
- **Audio**: Audio does not carry through the diffusion. The model invents new audio, which will not match the video. Add the original audio back after the workflow.
- **Seed Control**: Fix the seed for reproducible results. Use Randomize Seed for variation.
- **Video Length**: Longer videos (30+ seconds) may need more careful prompt tuning to maintain consistency across frames.
- **Beyond Faces**: To repurpose this template for a wardrobe, background, or lighting change, swap the reference image for one showing the desired outfit, scene, or lighting, and rewrite the prompt to describe that change instead (e.g. *"change the character's jacket to the one shown in the reference image, keep the pose and motion exactly the same"*). The rest of the pipeline — pipeline build, LoRA, latent generation, decode — stays the same.

## Troubleshooting

| Issue | Solution |
|-------|----------|
| **Artifacts or distortion around the edited area** | Lower `guidance_scale` (try 2.5–2.8) or increase `num_inference_steps`. |
| **The edit does not carry through the clip** | Make the first-frame edit clearer, or raise the LoRA weight toward 1.35. |
| **Parts that should not change are changing** | Lower the LoRA weight, and make the prompt explicit about what to keep. |
| **Motion lag or jitter** | Make sure the source video has a consistent frame rate. Set `stg_scale` to 1.0. |
| **Output is shorter than expected or the run fails on frame count** | Check that the source video has enough frames, and that `num_frames` and Trim Video `end_frame` match (see Frame count above). |
| **Out of memory (OOM)** | Use a lower quantization of the GGUF, such as Q2, in Load Component. You can also lower the source video's resolution or frame count. |
| **The model or LoRA is not found** | Check that the LoRA and GGUF are saved to the asset paths listed in **Steps**. |

## Related Workflows

- [LTX2-IC-LoRA](LTX2-IC-LoRA.md) – Another LTX IC-LoRA workflow
- [FirstAndLastFrameImage2Video](FirstAndLastFrameImage2Video.md) – Fill motion between first and last frames

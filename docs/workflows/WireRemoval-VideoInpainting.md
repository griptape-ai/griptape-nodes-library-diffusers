---
description: Remove wires, ropes or other unwanted objects from a video by painting over them with a mask. The model fills the gap with what should be behind it.
when_to_use: Use it to clean up a shot where something crosses in front of the action and you already have a mask for it. Use VideoInpaintingAndOutpaintingWANVace when you also want to extend the frame or supply first and last frames.
---

This workflow removes unwanted objects from a video with Wan 2.1 VACE. VACE takes a video and a mask together. A mask is a black and white video that works like a matte. Black areas stay as they are, and white areas are made new by the model. The template removes the climbing ropes in front of a climber and rebuilds the climber and the rock face behind them.

The prompt is blank. With no text asking for new content, the model fills each gap from the pixels around it and from the neighboring frames, so the repair stays steady from frame to frame. The mask is not made in this workflow. Draw it in a tool such as Nuke, or make it with a segmentation tool such as SAM, and load it as a video.

## What it connects

1. Two Load Video nodes supply the source video and the mask video.
1. [Build Pipeline](../nodes/LatentDiffusionPipelineBuilderNode.md) loads the model. The `pipeline_type` is `WanVACEPipeline`.
1. Two [Set Reference Media](../nodes/MediaGenConditioningNode.md) nodes pass the videos on. One holds the source video and the other holds the mask video.
1. [Create Empty Latent](../nodes/EmptyLatentNode.md) sets the video size and length. A number node named Width feeds both its width and its height. It makes a blank [latent](../guides/what-is-a-latent.md), the compressed form of a video that the model works in.
1. [Generate Latent](../nodes/DiffusionPipelineGenerateLatentNode.md) reads the prompt from a Text Input node. The source goes to `source_media` and the mask goes to `mask`. See [WAN VACE](../guides/generate-latent-by-model.md#wan-vace) for the settings specific to this model.
1. [Decode Media](../nodes/VaeDecodeNode.md) turns the result into a video. Set the playback speed in its `fps` parameter.
1. Compare Videos shows the source and the result side by side.

## Steps

1. Open the **WireRemoval-VideoInpainting** template from the workflow templates. If Build Pipeline shows an **Open Model Manager to Download** button, click it and wait for the download to finish. The workflow does not run until the model is downloaded.
1. Load your video in the source Load Video node and its mask in the other. White marks what to remove.
1. Leave the prompt blank for a clean removal, or describe only what should be in the gap.
1. Run the workflow.

The template opens with a sample climbing shot and its mask already loaded.

## Defaults

- Model: Wan 2.1 VACE 1.3B (`Wan-AI/Wan2.1-VACE-1.3B-diffusers`).
- Size: 1088 x 1088. The Width node sets both sides.
- Length: 49 frames, set as `num_frames` on Create Empty Latent.
- Frame rate: 16 frames per second, set as `fps` on Decode Media.
- Steps: 20.
- Guidance: 5.
- Conditioning scale: 1.0. A higher value follows the source more closely.
- `gray_masked_source`: on.
- Seed: 42.

## Tips

- Keep the mask tight around the object. Where an object blurs as it moves, make the mask a little larger so the blur does not leave a faint streak.
- Do not describe what you want removed in the prompt. A prompt such as "remove the rope" can make the rope more visible. Describe what belongs there instead, or leave the prompt blank.
- `gray_masked_source` is on by default. VACE expects the area to replace to be mid gray. Turn it off when you want to improve what is already there instead of replacing it.
- Change the seed on Generate Latent to get a different fill from the same inputs.

---
title: Generate Latent by model
description: Model-specific behavior of the Generate Latent node.
---

Generate Latent is the node that makes the image or the video. It takes a starting point, a [latent](what-is-a-latent.md) that is usually random noise, and cleans it up step by step to match your prompt. This cleaning-up is called denoising. The result is another latent, which Decode Media turns into pixels. Most of its settings work the same for every model. This page covers what differs for each model.

Each model section below lists only what is different for that model. A step is one round of the clean-up described above. Settings that are not mentioned work as they do in [Generate Latent](../nodes/DiffusionPipelineGenerateLatentNode.md).

## Masked denoising

Masked denoising repaints only part of an image. It is covered in [Rework an existing image or video](rework-an-existing-image-or-video.md#masked-denoising).

## LTX2

Full models default to 40 steps. Distilled models were retrained to need fewer steps. They include `LTX-2.5 Distilled`, hide `num_inference_steps` and follow a fixed schedule. They add `use_stage_2`, off by default. Off runs only the first pass, which generates the video. On runs the second pass instead, which refines the result.

The base, video-conditioning and IC-LoRA [pipeline types](how-pipelines-work.md#what-build-pipeline-decides) make video and audio together in one pass. The output latent carries the audio, and Decode Media adds it to the video. The HDR IC-LoRA path makes no audio.

`reference_media` takes Set Reference Media nodes, images or videos that set frames at chosen positions, like keyframes. It is hidden on the HDR IC-LoRA path.

`ic_lora_reference_media` appears when a [LoRA](../nodes/LoadLora.md) is connected through [Apply Runtime LoRA](../nodes/LoraActivationPipelineNode.md). It accepts Set Reference Media, image and video inputs. Images go to the pipeline as still references. Some of these LoRAs are called IC-LoRAs. An IC-LoRA is a LoRA that uses a reference image or video to steer the new video.

With an IC-LoRA that is not the HDR one, each reference video is rounded up to a length the model accepts by repeating its last frame, and cut to the output length if it is longer.

A LoRA whose file name contains `ic-lora-hdr` selects the HDR IC-LoRA path, which also shows `text_embeddings_path`. On that path, a mix of image and video references is rejected. If the reference videos differ in length, the shorter ones are padded by repeating their last frame.

`motion_speed` defaults to 1.0 and must be above 0. Values below 1.0 slow the motion down while playback speed stays the same. For example, 0.2 gives 5x slow motion with the LTX-2.5 slow-motion LoRA. It is hidden on the HDR IC-LoRA path.

## MiniMax-H3

Makes the video and its soundtrack together. The model-specific inputs are `prompt` and `reference_images`. There is no `guidance_scale` (how closely the model follows the prompt) or `negative_prompt` (what to steer away from), and the size comes from the input latent. Connect a Set Reference Media node to `reference_images` for a first or last frame, or leave it empty for text-only generation.

Connect this node straight to Decode Media. The latent carries the audio along with it.

`return_fully_denoised` makes the last step aim at a fully clean latent, so stopping early with `end_step`, the step the run stops at, still gives a clean result. MiniMax-H3 does not support it, and turning it on stops the run with a message.

To rework an existing video, turn `add_noise` on and feed an encoded video latent. Starting part way through the steps (`start_step` above 0) needs a latent that carries audio. That is the output of an earlier MiniMax-H3 Generate Latent run, or an encoded video that has an audio track. Otherwise the run stops with a message. Inpainting (repainting a masked area) and ControlNet (guides that steer the layout) are not available.

## MiniMax-H3 reference-to-video

`MiniMaxH3Ref2VAModularPipeline` replaces `reference_images` with `reference_media`, which takes up to 5 Set Reference Media nodes or raw image, video and audio artifacts. Use one image node with up to 9 images, one video node for each video, up to 3, and an audio node with up to 3 audio clips, or connect those artifacts directly. Direct audio connections need no frame-index or strength settings. A run takes at most 12 references in total. At least one image or video is required: audio cannot be used on its own.

Each video and each audio clip must be at least 2 seconds long. In the prompt, call images `<Picture 1>`, `<Picture 2>` and so on, videos `<Video 1>` and so on, and audio clips `<Audio 1>` and so on, each numbered from 1. **Retain Audio Track** is off by default on Set Reference Media. Turn it on to keep a video's soundtrack paired with its video reference. The result always gets a new soundtrack.

Audio numbers are shared between soundtracks and audio clips. Each video with **Retain Audio Track** on and a soundtrack takes the next `<Audio j>` first, in video order, and standalone audio clips continue the count. For example, with Retain Audio Track on for Video 1 and one audio clip, Video 1's soundtrack is `<Audio 1>` and the clip is `<Audio 2>`. A video with no soundtrack takes no audio number. The clip numbers in the **Reference Duration** warning count standalone clips only.

If the videos add up to more than 15 seconds, they are trimmed from the end. The last video is shortened if it can stay at least 2 seconds long, and otherwise it is dropped. The audio clips get their own 15 seconds and are trimmed the same way. What was cut is shown in the **Reference Duration** warning on the node, which lists video and audio trims separately, and is written to the log.

`reference_image_short_edge` defaults to 2048 and sets the shorter side of the image references in pixels. It does not change the output size. The memory estimate does not count the extra data the reference images add, so it can show less than the real use.

## Flux3

`num_inference_steps` defaults to 50 for the base type and 16 for the distilled type. The base type shows `negative_prompt` and `guidance_scale` (default 3.5). The distilled type shows neither.

`reference_images` takes up to 10 images from Set Reference Media, or one image connected directly. Video is not supported. Size comes from the input latent.

For layout control, type a JSON list of regions after your prompt. Mention each region in the prompt as `<id>`. Boxes are `[y_min, x_min, y_max, x_max]` on a 0 to 1000 scale. Layout takes effect only when a prompt upsampler is selected on Build Pipeline (see [Build Pipeline by model](build-pipeline-by-model.md#flux3)). With `Disabled`, the JSON stays plain prompt text.

- Without reference images, each region has `id`, `bbox` (its box) and `desc` (a description).
- With reference images, each region has `id`, `from`, `src_bbox`, `tgt_bbox` and `desc`:
  - `from` says where the item comes from: `ref_image_0`, `ref_image_1` and so on, or `target` for new content.
  - `src_bbox` is the box around the item in its reference image. It is null for `target`.
  - `tgt_bbox` is the box where the item goes in the output.

A worked example without reference images. The prompt is `A red kite over <1> and a small boat on <2>`, followed by:

```json
[
  {"id": 1, "bbox": [0, 100, 300, 600], "desc": "a hill with green grass"},
  {"id": 2, "bbox": [700, 200, 900, 500], "desc": "a calm lake"}
]
```

Each box is `[y_min, x_min, y_max, x_max]`, so the first region covers the top of the image from 0 to 300 down and 100 to 600 across.

## Qwen Image 2.1

Qwen Image 2.1 and Qwen Image 2.1 Turbo make images. Both support image-to-image, partial denoising with `start_step`, [masked denoising](rework-an-existing-image-or-video.md#masked-denoising) and images with an alpha channel (transparency).

`reference_images` takes up to 10 images from a Set Reference Media node, or one image wired in directly. Only images are accepted, and more than 10 stops the run with a message.

Guidance works through `true_cfg_scale`. It defaults to 1.0, which leaves guidance off. Set it above 1.0 and give a `negative_prompt` to turn it on. `num_inference_steps` defaults to 40.

Turbo follows a fixed 8-step schedule that is saved with the model. It hides `num_inference_steps`, `negative_prompt` and `true_cfg_scale`, so it has no guidance controls.

## WAN Animate 2

Animates the character in `image` with the motion of `driving_video`, an ordinary video with no pose or face video needed. Both are required. The image and every driving frame are stretched to the width and height of the input latent, so match the image's aspect ratio when you create the latent.

The driving video needs at least `num_frames` frames at 24 fps. Extra frames at the end are ignored. `driving_video_fps` defaults to 0, which uses the frames as they are. Set it to the recorded rate to resample to 24 fps first.

Videos longer than `segment_frame_length` (default 81) are made in overlapping segments. `prev_segment_conditioning_frames` (default 1) sets the overlap. Both must be of the form 4N + 1, which means a multiple of 4 plus 1: 1, 5, 9, 13 and so on. The model rejects other values. The overlap must be smaller than the segment length. `prompt_ref` is empty by default, which uses the model's built-in reference prompt.

The defaults are 40 steps and `guidance_scale` 3.0. With the distilled checkpoint they are 10 and 1.0. Starting part way through the steps works only when the video fits in one segment, and the input latent must come from another WAN Animate 2 run. Inpainting and ControlNet are not supported. `add_noise` works only with `start_step` at 0, where it gives the same fresh noise as Create Noise Latent, so the default setting works with Create Empty Latent. It cannot re-noise an existing video, so a `start_step` above 0 with `add_noise` on stops the run with a message. The first run compiles the transformer, a one-time setup that makes it slower than later runs.

`return_fully_denoised` makes the last step aim at a fully clean latent. WAN Animate 2 does not support it, because each segment builds on the previous segment's finished pixels. Turning it on stops the run with a message.

## WAN VACE

WAN VACE is a WAN model for editing or extending video from a source video, an optional mask and reference images. It adds `source_media`, `mask` and `reference_media` inputs, each from a Set Reference Media node or a direct image or video connection. `guidance_scale` defaults to 5.0 and `conditioning_scale` to 1.0. A higher `conditioning_scale` makes the result follow the source more closely. `mask` and `reference_media` need `source_media` connected, otherwise the run stops with a message. `reference_media` takes at most 8 images. A video connected there counts as one reference per frame, so it is easy to go over the limit.

With `gray_masked_source` on, the default, source pixels under white mask areas are replaced with gray before generation, so the model does not see what it is replacing. It has no effect without a connected `mask`. Turn it off for edits that should follow the original, such as recoloring. Frames with no source content are gray either way. If you leave out `mask`, it is made from `source_media`: black where the source has content and white elsewhere.

For the settings every model shares, see [Generate Latent](../nodes/DiffusionPipelineGenerateLatentNode.md).

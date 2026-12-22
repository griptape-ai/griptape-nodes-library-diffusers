---
description: Bundles reference images, a video or audio clips, with a frame position and strength for each image or video, so the model can use them as guidance.
when_to_use: Use it when a generation should start from, end on, or be guided by existing frames, such as a plate's first and last frame or a set of reference stills.
---

## When to use it

This node bundles footage you already have, as images or a video, so the model can use it as guidance. This guidance is called conditioning. Each item gets a frame position and a strength.

You want a generated video or edited image to follow footage you already have. Feed it the first and last frame of a shot to bridge the gap between them, or a few reference stills to steer the look. Connect the result to the matching conditioning input on [Generate Latent](DiffusionPipelineGenerateLatentNode.md).

## Where it fits

```text
Build Pipeline ───────────────────────────────────┐
                                                  ├─→ Generate Latent → Decode
Load Image (first) ───┐                           │
Load Image (last)  ───┴→ [Set Reference Media] ───┘
```

## What it needs

- Connect the pipeline to this node first. The inputs change to the layout that suits that model.
- Fill every image or video input the node shows. A missing one stops the run with a message.
- Connect the same pipeline to Generate Latent. The input that takes `output_reference_media` appears there once the pipeline is connected. Its name depends on the model: `reference_images` for image-only models such as WAN Image-to-Video, Flux2 and Qwen Edit, `reference_media` for models that take images or video such as LTX, LTX2, MiniMax-H3 ref2va and WAN VACE, and `source_media` for the WAN VACE source video.

![Set Reference Media](../assets/nodes/media-gen-conditioning.png)

## What each pipeline offers

| Pipeline | Layout |
|----------|--------|
| None connected | Image, video or audio. Image presets: Custom (default), First + Middle + Last, First + Last, First frame. Audio takes 1 to 3 clips, with no strength or frame position. |
| LTX, LTX2 | Same as none connected, but First + Middle + Last is the default preset. |
| WAN Image-to-Video | Images only. Presets: First + Last (default), First frame. No strength. |
| WAN VACE | Image or video, image by default. The same presets as LTX, with no strength. Custom allows up to 8 images with no strength. Video has a frame index and no strength. |
| WAN Animate | Video only, with no strength or frame index. |
| MiniMax-H3 | Images only. Presets: First + Last (default), First frame. No strength. |
| MiniMax-H3 ref2va | Image, video or audio, image by default. Up to 9 images, with no strength or frame position. Audio takes 1 to 3 clips. |
| Flux2 Klein, Flux2 Dev | Images only, 1 to 8 images, with no strength or frame position. |
| Flux3, Flux3 Distilled | Images only, 1 to 10 images, with no strength or frame position. |
| Qwen Edit | Images only, 1 to 8 images, with no strength or frame position. |
| Qwen Image 2.1 | Images only, 0 to 10 images, with no strength or frame position. |
| HunyuanVideo 1.5 Image-to-Video | First frame only, with no strength. |

For MiniMax-H3 ref2va, a video node holds one video. Use one node per video, up to three, and connect them all to `reference_media`. Each video must be at least 2 seconds, or the run stops with a message. All videos together should stay within 15 seconds: when they run longer, the last video is shortened, or dropped if it cannot stay at 2 seconds, and a warning is shown. **Retain Audio Track** is off by default. Turn it on to keep the video's soundtrack paired with its video reference. The soundtrack then takes an `<Audio j>` number in the prompt before any standalone audio clip: with it on for Video 1 and one audio clip, the soundtrack is `<Audio 1>` and the clip is `<Audio 2>`.

For MiniMax-H3 ref2va audio, use a separate node in audio mode and connect it to `reference_media` as well. To use only a soundtrack, connect an audio file, or a video in audio mode; only its soundtrack is used. Audio needs at least one image or video alongside it, and the run allows at most 12 references in total. Each audio clip must be at least 2 seconds. All audio clips together should stay within 15 seconds, trimmed from the end like videos. Audio and video each have their own 15 seconds.

Audio works only with MiniMax-H3 ref2va. With no pipeline connected, audio is offered too, but Generate Latent stops the run with a message if its pipeline does not accept audio.

A pipeline that does not support conditioning stops the run with a message.

## Parameters

### pipeline

Optional. Connecting a pipeline swaps the inputs to that model's layout. When the layout changes, connections to image, video and audio inputs that exist in the new layout, and to `output_reference_media`, are reconnected. Disconnecting the pipeline leaves the current layout as it is.

### conditioning_type

Shown as **Conditioning Type**. Choose `image`, `video` or `audio`. Only the choices the pipeline supports are listed. Changing it rebuilds the inputs, so any images, video or audio already connected to them are removed and the inputs start empty.

### image_preset

Shown as **Preset**. A named arrangement of image slots. The choices and the default depend on the pipeline. **Custom** lets you set any number of images and place each one yourself. Named presets lock the frame positions: with First + Last, the first image is pinned to the first frame and the second to the last. Presets have no frame index fields. Changing the preset or the number of images rebuilds all image inputs, so set them before you connect images.

### number_of_images

Shown as **Number of Images**. How many image inputs to show. It is shown for **Custom**, and for pipelines that take any number of images (Flux2, Flux3, Qwen Edit, Qwen Image 2.1, MiniMax-H3 ref2va). Presets fix the count. The range is 0 to 8 with no pipeline connected, and differs for some pipelines (see the table). The default is the lowest number in the range.

### image_0

Shown as **Image**. Present for every image slot as `image_N`, counting from 0. An image input. It is required: the run stops with a message if any shown image input is empty.

### image_0_frame_index

Shown as **Frame Index**. Present for every image slot as `image_N_frame_index`, counting from 0. The frame of the output video where that image is applied, starting at 0 for the first frame. Shown only for **Custom** on pipelines that place images by frame.

### image_0_strength

Shown as **Strength**. Present for every image slot as `image_N_strength`. A value from 0.0 to 1.0, default 1.0. Higher values follow the image more closely. Shown only on pipelines that use a strength.

### video

The conditioning video, shown in video mode. It is required in video mode.

### video_frame_index

Shown as **Video Frame Index**. In video mode, the frame of the output where the conditioning video starts. The default is 0.

### video_strength

In video mode, how strongly the video guides the result. A value from 0.0 to 1.0, default 1.0.

### video_retain_audio_track

Shown as **Retain Audio Track** only for MiniMax-H3 ref2va videos. Off by default. Turn it on to keep the soundtrack paired with the video reference. A video with a soundtrack and this on takes the next `<Audio j>` number, in video order, before standalone audio clips, so the clips' numbers move up by one for each such video.

### number_of_audio_clips

Shown as **Number of Audio Clips**. In audio mode, how many audio inputs to show, from 1 to 3. The default is 1. Changing it rebuilds all audio inputs, so set it before you connect audio.

### audio_0

Shown as **Audio 1**. Present for every audio slot as `audio_N`, counting from 0, and shown as **Audio N+1**. Connect an audio file, for example from Load Audio, or a video. For a video, only its soundtrack is used. It is required: the run stops with a message if any shown audio input is empty.

### output_reference_media

Shown as **Reference Media Output**. The package of images or video with their frame positions and strengths, or of audio clips. Connect it to the matching input on Generate Latent.

## Tips

- To place an image at a specific frame, set **Custom** and use its frame index. Presets cannot be moved.

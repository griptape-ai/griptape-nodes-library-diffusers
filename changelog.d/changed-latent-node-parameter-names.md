- **Breaking:** Parameter names on `Encode Media`, `Encode Masked Media`, `Decode Media`,
  `Decode HDR Media`, `Save Latent`, `Convert Latent to Media`, `Estimate Pipeline Memory`,
  `Set Latent Mask`, `Composite Latents with Mask`, `Load Component`, `Load Scheduler`,
  `Load LoRA`, `Load ControlNet`, `Apply ControlNet` and `Reference Media` now match their
  labels. Reconnect and reset these in saved workflows: `latent_tensor` is now `input_latent`
  (`output_latent` on `Encode Media`), `latents` is now `output_latent`, `image` is now
  `input_image`, `mask_image` is now `mask`, `file_path` is now `output_file`, `latent` is now
  `input_latent`, `model_family` is now `provider`, `config_source` and `config_path` are now
  `config`, `folder_path` is now `component_folder`, `text_config` is now `scheduler_config` and
  `component_output` is now `output_component`, and the `Load LoRA` output `loras` is now
  `output_lora`, the `Load ControlNet` output `control_net` is now `output_controlnet`, and on
  `Apply ControlNet` `control_nets` is now `controlnets` and `control_parameters` is now
  `controlnet_parameters`, and on `Reference Media` `mode` is now `conditioning_type`,
  `num_images` is now `number_of_images`, `frame_index` is now `video_frame_index` and
  `conditioning` is now `output_reference_media`. The `Load Scheduler` file input is labeled
  `Config` instead of `Config Path`. `Convert Latent to Media` also gets a `randomize_seed`
  option, and its `seed` defaults to 42 instead of 0, with no special -1 value.
  On `Generate Latent`, the Reference Media inputs are now `reference_images` for image-only models
  (`conditioning_images` on WAN Image-to-Video, HunyuanVideo 1.5 I2V and MiniMax-H3,
  `image_references` on Qwen Edit, `image` on Flux Kontext) and `reference_media` for models that
  also take video (`media_conditions` on LTX and LTX2, `references` on MiniMax-H3 ref2va,
  `reference_images` on WAN VACE). Flux Kontext's input now also accepts a `Reference Media` node
  with one image. WAN Animate's `mode` is now `animation_mode`, and `Save EXR` `media` is now
  `input_media`.
  LTX2's `reference_conditions` is now `ic_lora_reference_media`. On `Decode HDR Media` and
  `Convert Latent to Media`, `raw_media` is now `output_raw_media`.

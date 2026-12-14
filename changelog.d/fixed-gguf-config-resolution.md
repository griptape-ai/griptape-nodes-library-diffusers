- A single file (`.gguf`, `.safetensors`, ...) loaded through `Load Component` now takes its config
  from the `Build Pipeline` node's model when `Config (Optional)` is blank, instead of looking for
  the wrong model's config. If no cached config matches exactly, it prefers one that can load all
  model weights over one that cannot. If no model type is registered for the selected pipeline, it
  also checks cached configs from other models offered by that pipeline.
  [#43](https://github.com/griptape-ai/griptape-nodes-library-diffusers/issues/43)

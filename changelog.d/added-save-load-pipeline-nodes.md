- Added `Save Pipeline` and `Load Pipeline` nodes. `Save Pipeline` takes the output of
  `Pipeline Builder` and saves it in one of two modes. `Config Only` writes a small YAML recipe that
  records the model, LoRAs, and quantization, and `Load Pipeline` rebuilds the pipeline from it.
  `Full Pipeline` writes the built weights to a folder, with fused LoRAs and quantization already
  applied, so loading skips that work. `Load Pipeline` reads either one and outputs a
  `Pipeline Config` to wire in wherever `Pipeline Builder` would go. `Full Pipeline` does not support
  modular pipelines (Flux3, WAN Animate 2 and MiniMax-H3) yet. Use `Config Only` for those.

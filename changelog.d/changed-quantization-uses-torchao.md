- **Breaking:** `Build Pipeline` now applies `quantization_mode` (`fp8`, `int8` or `int4`) with torchao
  instead of optimum-quanto and bitsandbytes. Only linear layers are quantized, so convolution-heavy
  parts such as VAEs keep their full-size weights and use more memory than before. `int4` now needs a
  CUDA graphics card. A `Save Pipeline` Full Pipeline folder that holds quantized weights now loads
  with a plain `from_pretrained`. Folders saved with an earlier version's quantization cannot be
  loaded: rebuild the pipeline with `quantization_mode` set and save it again.

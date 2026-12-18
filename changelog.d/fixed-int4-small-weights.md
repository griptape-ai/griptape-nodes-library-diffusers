- `Build Pipeline` with `quantization_mode` `int4` no longer breaks FLUX.2 [dev]. It produced a blank,
  artifacted image because its text encoder and transformer were quantized far too coarsely; they now
  quantize at normal 4-bit accuracy. Other models' `int4` output is unchanged.
  https://github.com/griptape-ai/griptape-nodes-library-diffusers/issues/195

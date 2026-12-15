- `Build Pipeline` now applies `quantization_mode` to supported model components, such as the
  transformer and text encoder, as they load instead of after the whole pipeline is built. This lowers
  peak memory, so large models like LTX-2 build on smaller machines. Other components are quantized
  after loading, as before.

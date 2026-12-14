- `Build Pipeline` with an LTX-2 model now applies `quantization_mode` (`fp8`, `int8` or `int4`) while
  each part loads, instead of loading everything at full size first. Parts you connect through
  component overrides are quantized the same way; a GGUF transformer is left unchanged. With `int4`
  the text encoder loads in about 8 GB instead of about 24 GB, so LTX-2 builds on smaller machines.
  `int4` now uses bitsandbytes (nf4), or quanto on machines without it (Intel Macs); `int8` and `fp8`
  use quanto. Only the transformer, text encoder and connectors are quantized, because the VAE, audio
  VAE and vocoder have no linear layers. `Save Pipeline` in Full Pipeline mode saves a quantized
  LTX-2 pipeline.

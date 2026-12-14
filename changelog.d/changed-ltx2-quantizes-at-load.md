- `Build Pipeline` with an LTX-2 model now applies `quantization_mode` (`fp8`, `int8` or `int4`) as the
  transformer, text encoder and connectors load, instead of loading everything at full size first, so
  LTX-2 builds on smaller machines. `int4` uses bitsandbytes (nf4), or quanto on machines without it;
  `int8` and `fp8` use quanto. The VAE, audio VAE and vocoder are quantized after loading.

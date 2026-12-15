- **Breaking:** `Build Pipeline` now applies `quantization_mode` (`fp8`, `int8` or `int4`) with torchao
  instead of optimum-quanto and bitsandbytes, and `int4` needs an NVIDIA graphics card. Full Pipeline
  folders saved with quantization before this change won't load: rebuild and save them again.

- A component from Load Component now runs on the GPU in WAN, WAN I2V, WAN Animate, WAN VACE, and
  HunyuanVideo 1.5 (text and image to video) builds, instead of staying on the CPU and failing with
  `Input type (CUDABFloat16Type) and weight type (CPUBFloat16Type) should be the same`. When the GPU
  can't hold every component, or every component comes from Load Component, these builds now use the
  normal placement and CPU offload instead of the device map.
  [#170](https://github.com/griptape-ai/griptape-nodes-library-diffusers/issues/170)

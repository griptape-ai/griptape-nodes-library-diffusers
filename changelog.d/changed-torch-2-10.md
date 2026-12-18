- The library now installs PyTorch 2.10 (was 2.7), so torchao's quantization kernels load instead of
  being skipped. NVIDIA drivers too old for CUDA 12.6 or newer fall back to a CPU build of torch.

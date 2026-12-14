- `Build Pipeline` now builds the model you selected when a workflow is reopened from disk. Before,
  picking a model that is not the first one listed for its pipeline type (for example
  `Wan2.2-I2V-A14B` instead of `Wan2.1-I2V-14B-480P`) could build the first one instead, and
  generating then failed with a tensor size mismatch.

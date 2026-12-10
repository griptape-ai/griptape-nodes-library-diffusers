- `estimate-workflow-memory` now rebuilds each pipeline from the workflow's nodes and connections
  instead of the pipeline saved from its last run, and estimates every Generate Latent and Estimate
  Pipeline Memory node that starts from Create Noise Latent or Create Empty Latent, including ones
  behind Apply ControlNet, Apply Runtime LoRA or node groups. Generations that start from Encode
  Media are skipped with a warning, and a setting wired from Start Flow stops the estimate with a
  message naming it, unless it is a size given with `--width`, `--height` or `--num-frames`.

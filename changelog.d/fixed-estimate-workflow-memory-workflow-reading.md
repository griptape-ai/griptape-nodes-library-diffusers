- `estimate-workflow-memory` now rebuilds each pipeline from the workflow's Build Pipeline settings
  and connections instead of the pipeline value saved on its nodes, and estimates each Generate
  Latent node with the pipeline wired into it, so the estimate matches what the workflow will run.
  Workflows that use Apply ControlNet or Apply Runtime LoRA, multi-stage workflows, and fully custom
  pipelines are now estimated in full; before, they failed or reported only one stage. A setting
  wired from another node is read through its wire; one that only exists when the workflow runs,
  such as a Start Flow input, now stops the estimate with a message naming it, so preconfigured
  workflows are no longer estimated from values saved on their last run.

- `Generate Latent` has an `ignore_input_seed` setting. Turn it on, with `add_noise` on, in a chained
  `Generate Latent` to use that node's own `seed` and `randomize_seed` instead of continuing the random
  sequence of the node before it. It is off by default, so saved workflows give the same results.
  [#199](https://github.com/griptape-ai/griptape-nodes-library-diffusers/issues/199)

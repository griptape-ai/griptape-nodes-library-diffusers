- `Generate Latent` with the WAN Animate 2 pipeline accepts `add_noise` when `start_step` is 0, and
  starts from fresh noise. A `start_step` above 0 with `add_noise` on still stops the run with a
  message, because an existing video cannot be re-noised.

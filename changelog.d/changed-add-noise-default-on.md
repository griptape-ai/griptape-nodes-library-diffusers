- `Generate Latent` now has `add_noise` on by default, and the templates that started from
  `Create Noise Latent` now start from `Create Empty Latent`. The seed for these templates is now
  set on `Generate Latent`. The LTX2 Lora templates keep `add_noise` off. Saved workflows keep the
  value they saved. A `Generate Latent` added without setting `add_noise`, for example by a
  script, now adds noise. Turn `add_noise` off when the input is a `Create Noise Latent`, which is
  already noise.

- `Set Latent Mask` supports video masks with LTX, LTX2 and WAN Text-to-Video: `mask` now accepts a
  video, which maps causally onto latent frames. Image masks resize to the latent's spatial
  dimensions and expand across its batch and channels. LTX2 also accepts `Media Gen Conditioning`
  and IC-LoRA references together with a mask. Frames pinned at frame index 0 keep their
  conditioning.

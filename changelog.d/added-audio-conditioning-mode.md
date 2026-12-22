- `Set Reference Media` now offers `audio` under **Conditioning Type** with no pipeline connected and
  with MiniMax-H3 ref2va. **Number of Audio Clips** shows 1 to 3 audio inputs, each taking an audio
  file from `Load Audio` or a video, whose soundtrack alone is used. Connect the audio node to
  `reference_media` on `Generate Latent`, which now takes up to 5 nodes, and refer to the clips as
  `<Audio 1>` and so on in the prompt. ref2va allows at most 12 references in total, needs an image
  or video alongside audio, and needs each clip to be at least 2 seconds. Audio clips over 15 seconds
  in total are trimmed from the end, listed in the **Reference Duration** warning. MiniMax-H3 ref2va video mode now has a
  **Retain Audio Track** toggle, off by default. With it on, the video's soundtrack takes the next
  `<Audio j>` number before standalone clips, so Video 1's soundtrack is `<Audio 1>` and the first
  clip becomes `<Audio 2>`. Other pipelines stop the run with a message when they receive audio.

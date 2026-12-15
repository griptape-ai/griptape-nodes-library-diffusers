from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from griptape.artifacts import ImageUrlArtifact
from griptape.artifacts.audio_url_artifact import AudioUrlArtifact
from griptape.artifacts.video_url_artifact import VideoUrlArtifact

pytest.importorskip("torch", reason="Uses the real MiniMax-H3 reference dataclasses; run `make test/exec`.")
pytest.importorskip("diffusers", reason="Uses the real MiniMax-H3 reference dataclasses; run `make test/exec`.")

import torch  # noqa: E402
from diffusers.modular_pipelines.minimax_h3.references import (  # noqa: E402
    MiniMaxH3AudioReference,
    MiniMaxH3ImageReference,
    MiniMaxH3VideoReference,
)
from PIL import Image  # noqa: E402

from modular_diffusion_nodes_library.latent_pipeline_drivers.minimax_h3_ref2va import (  # noqa: E402
    MiniMaxH3Ref2VALatentPipelineDriver,
    _temporary_reference_image_short_edge,
)
from modular_diffusion_nodes_library.parameters.media_gen_conditioning.conditioning_payload import (  # noqa: E402
    ConditioningInputValue,
    MediaGenConditioningPayload,
)
from modular_diffusion_nodes_library.utils.conditioning_utils import ConditioningMode  # noqa: E402
from modular_diffusion_nodes_library.utils.minimax_h3_ref2va_utils import (  # noqa: E402
    LoadedReferenceAudio,
    LoadedReferenceVideo,
    load_reference_audio,
)


@pytest.fixture
def fake_video_loader(monkeypatch: pytest.MonkeyPatch) -> list[Path]:
    import diffusers.modular_pipelines.minimax_h3.references as references_module

    loaded_paths: list[Path] = []

    def from_file(cls: type[MiniMaxH3VideoReference], media: str | Path) -> MiniMaxH3VideoReference:
        path = Path(media)
        loaded_paths.append(path)
        frame_count = 200 if path.name == "long.mp4" else 30
        return MiniMaxH3VideoReference(
            frames=[Image.new("RGB", (2, 2), (index, 0, 0)) for index in range(frame_count)],
            fps=10.0,
            audio=None,
        )

    monkeypatch.setattr(references_module.MiniMaxH3VideoReference, "from_file", classmethod(from_file))
    return loaded_paths


def _image_payload(path: str) -> MediaGenConditioningPayload:
    return MediaGenConditioningPayload(
        mode=ConditioningMode.IMAGE,
        entries=(
            ConditioningInputValue(
                artifact=ImageUrlArtifact(value=path),
                frame_index=0,
                strength=1.0,
                kind="image",
            ),
        ),
    )


def _video_payload(path: str, *, retain_audio_track: bool = False) -> MediaGenConditioningPayload:
    return MediaGenConditioningPayload(
        mode=ConditioningMode.VIDEO,
        entries=(
            ConditioningInputValue(
                artifact=VideoUrlArtifact(value=path),
                frame_index=0,
                strength=1.0,
                kind="video",
                retain_audio_track=retain_audio_track,
            ),
        ),
    )


def test_reference_builder_orders_images_first_then_videos(
    monkeypatch: pytest.MonkeyPatch,
    fake_video_loader: list[Path],
) -> None:
    from modular_diffusion_nodes_library.latent_pipeline_drivers import minimax_h3_ref2va as driver_module

    video_paths: list[str] = []

    def load_video(artifact: Any) -> LoadedReferenceVideo:
        video_paths.append(artifact.value)
        frames = [Image.new("RGB", (2, 2)) for _ in range(30)]
        reference = MiniMaxH3VideoReference(frames=frames, fps=10.0, audio=torch.ones(1), sample_rate=44100)
        return LoadedReferenceVideo(reference=reference, duration_seconds=3.0)

    monkeypatch.setattr(driver_module, "load_reference_video", load_video)
    monkeypatch.setattr(driver_module, "resolve_conditioning_image", lambda artifact: Image.new("RGB", (2, 2)))

    references = MiniMaxH3Ref2VALatentPipelineDriver._build_references(
        [
            _video_payload("video-a.mp4"),
            _image_payload("image.png"),
            _video_payload("video-b.mp4"),
            _video_payload("video-c.mp4"),
        ],
        32000,
    )

    assert isinstance(references[0], MiniMaxH3ImageReference)
    assert all(isinstance(reference, MiniMaxH3VideoReference) for reference in references[1:])
    assert video_paths == ["video-a.mp4", "video-b.mp4", "video-c.mp4"]
    assert fake_video_loader == []
    assert [reference.fps for reference in references[1:]] == [10.0, 10.0, 10.0]
    assert all(reference.audio is None for reference in references[1:])
    assert all(reference.sample_rate is None for reference in references[1:])


def test_reference_builder_slices_trimmed_frames(
    monkeypatch: pytest.MonkeyPatch,
    fake_video_loader: list[Path],
) -> None:
    from modular_diffusion_nodes_library.latent_pipeline_drivers import minimax_h3_ref2va as driver_module

    def load_video(artifact: Any) -> LoadedReferenceVideo:
        frames = [Image.new("RGB", (2, 2)) for _ in range(200)]
        reference = MiniMaxH3VideoReference(frames=frames, fps=10.0, audio=torch.ones(1), sample_rate=44100)
        return LoadedReferenceVideo(reference=reference, duration_seconds=20.0)

    monkeypatch.setattr(driver_module, "load_reference_video", load_video)

    references = MiniMaxH3Ref2VALatentPipelineDriver._build_references([_video_payload("long.mp4")], 32000)

    assert len(references) == 1
    assert len(references[0].frames) == 150
    assert references[0].fps == 10.0
    assert references[0].audio is None
    assert references[0].sample_rate is None
    assert fake_video_loader == []


def test_reference_image_short_edge_override_is_restored_after_failure() -> None:
    class _Config:
        def __init__(self) -> None:
            self.reference_image_short_edge = 2048

    class _Pipeline:
        def __init__(self) -> None:
            self.config = _Config()

        def update_components(self, **kwargs: int) -> None:
            for name, value in kwargs.items():
                setattr(self.config, name, value)

    pipe = _Pipeline()
    with pytest.raises(RuntimeError, match="generation failed"):
        with _temporary_reference_image_short_edge(pipe, 512):
            assert pipe.config.reference_image_short_edge == 512
            raise RuntimeError("generation failed")

    assert pipe.config.reference_image_short_edge == 2048


def _audio_payload(*paths: str) -> MediaGenConditioningPayload:
    return MediaGenConditioningPayload(
        mode=ConditioningMode.AUDIO,
        entries=tuple(
            ConditioningInputValue(artifact=AudioUrlArtifact(value=path), frame_index=0, strength=1.0, kind="audio")
            for path in paths
        ),
    )


def _install_audio_loader(monkeypatch: pytest.MonkeyPatch, clips: dict[str, tuple[int, int, float]]) -> None:
    """Map each path to (channels, sample_rate, seconds); the waveform holds the clip's slot index."""
    from modular_diffusion_nodes_library.latent_pipeline_drivers import minimax_h3_ref2va as driver_module

    def load_audio(artifact: Any) -> LoadedReferenceAudio:
        channels, sample_rate, seconds = clips[artifact.value]
        marker = float(list(clips).index(artifact.value) + 1)
        waveform = torch.full((channels, round(seconds * sample_rate)), marker)
        reference = MiniMaxH3AudioReference(audio=waveform, sample_rate=sample_rate)
        return LoadedReferenceAudio(reference=reference, duration_seconds=seconds)

    monkeypatch.setattr(driver_module, "load_reference_audio", load_audio)
    monkeypatch.setattr(driver_module, "resolve_conditioning_image", lambda artifact: Image.new("RGB", (2, 2)))


def test_reference_builder_keeps_and_normalizes_a_video_soundtrack(monkeypatch: pytest.MonkeyPatch) -> None:
    from modular_diffusion_nodes_library.latent_pipeline_drivers import minimax_h3_ref2va as driver_module

    def load_video(artifact: Any) -> LoadedReferenceVideo:
        reference = MiniMaxH3VideoReference(
            frames=[Image.new("RGB", (2, 2)) for _ in range(30)],
            fps=10.0,
            audio=torch.ones(1, 44100 * 3),
            sample_rate=44100,
        )
        return LoadedReferenceVideo(reference=reference, duration_seconds=3.0)

    monkeypatch.setattr(driver_module, "load_reference_video", load_video)

    references = MiniMaxH3Ref2VALatentPipelineDriver._build_references(
        [_video_payload("video-with-audio.mp4", retain_audio_track=True)], 32000
    )

    (reference,) = references
    assert reference.audio is not None
    assert reference.audio.shape[0] == 2
    assert abs(reference.audio.shape[1] - 96000) < 100
    assert reference.sample_rate == 32000


def test_reference_builder_trims_kept_soundtrack_to_video_duration(monkeypatch: pytest.MonkeyPatch) -> None:
    from modular_diffusion_nodes_library.latent_pipeline_drivers import minimax_h3_ref2va as driver_module

    def load_video(artifact: Any) -> LoadedReferenceVideo:
        reference = MiniMaxH3VideoReference(
            frames=[Image.new("RGB", (2, 2)) for _ in range(200)],
            fps=10.0,
            audio=torch.ones(2, 44100 * 20),
            sample_rate=44100,
        )
        return LoadedReferenceVideo(reference=reference, duration_seconds=20.0)

    monkeypatch.setattr(driver_module, "load_reference_video", load_video)

    references = MiniMaxH3Ref2VALatentPipelineDriver._build_references(
        [_video_payload("long-video.mp4", retain_audio_track=True)], 44100
    )

    (reference,) = references
    assert len(reference.frames) == 150
    assert reference.audio is not None
    assert reference.audio.shape == (2, 44100 * 15)
    assert reference.sample_rate == 44100


def test_reference_builder_still_strips_soundtrack_by_default(monkeypatch: pytest.MonkeyPatch) -> None:
    from modular_diffusion_nodes_library.latent_pipeline_drivers import minimax_h3_ref2va as driver_module

    def load_video(artifact: Any) -> LoadedReferenceVideo:
        reference = MiniMaxH3VideoReference(
            frames=[Image.new("RGB", (2, 2)) for _ in range(30)],
            fps=10.0,
            audio=torch.ones(2, 44100 * 3),
            sample_rate=44100,
        )
        return LoadedReferenceVideo(reference=reference, duration_seconds=3.0)

    monkeypatch.setattr(driver_module, "load_reference_video", load_video)

    references = MiniMaxH3Ref2VALatentPipelineDriver._build_references([_video_payload("video.mp4")], 32000)

    (reference,) = references
    assert reference.audio is None
    assert reference.sample_rate is None


def test_reference_builder_appends_audio_after_images_and_videos(monkeypatch: pytest.MonkeyPatch) -> None:
    from modular_diffusion_nodes_library.latent_pipeline_drivers import minimax_h3_ref2va as driver_module

    def load_video(artifact: Any) -> LoadedReferenceVideo:
        reference = MiniMaxH3VideoReference(frames=[Image.new("RGB", (2, 2)) for _ in range(30)], fps=10.0)
        return LoadedReferenceVideo(reference=reference, duration_seconds=3.0)

    monkeypatch.setattr(driver_module, "load_reference_video", load_video)
    _install_audio_loader(monkeypatch, {"voice.wav": (1, 32000, 3.0), "music.wav": (2, 32000, 4.0)})

    references = MiniMaxH3Ref2VALatentPipelineDriver._build_references(
        [_audio_payload("voice.wav", "music.wav"), _video_payload("video.mp4"), _image_payload("image.png")],
        32000,
    )

    assert [reference.kind for reference in references] == ["image", "video", "audio", "audio"]
    voice, music = references[2], references[3]
    assert voice.audio.shape == (2, 96000)
    assert music.audio.shape == (2, 128000)
    assert (voice.audio == 1.0).all()
    assert (music.audio == 2.0).all()
    assert voice.sample_rate == music.sample_rate == 32000


def test_reference_builder_resamples_audio_to_the_vae_rate(monkeypatch: pytest.MonkeyPatch) -> None:
    _install_audio_loader(monkeypatch, {"voice.wav": (1, 48000, 3.0)})

    references = MiniMaxH3Ref2VALatentPipelineDriver._build_references(
        [_image_payload("image.png"), _audio_payload("voice.wav")], 32000
    )

    audio = references[1]
    assert audio.sample_rate == 32000
    assert audio.audio.shape[0] == 2
    assert abs(audio.audio.shape[1] - 96000) < 100


def test_reference_builder_trims_audio_to_fifteen_seconds(monkeypatch: pytest.MonkeyPatch) -> None:
    _install_audio_loader(monkeypatch, {"a.wav": (2, 32000, 8.0), "b.wav": (2, 32000, 6.0), "c.wav": (2, 32000, 3.0)})

    references = MiniMaxH3Ref2VALatentPipelineDriver._build_references(
        [_image_payload("image.png"), _audio_payload("a.wav", "b.wav", "c.wav")], 32000
    )

    assert [reference.audio.shape[1] for reference in references[1:]] == [256000, 192000]


def _write_wav(path: Path, *, layout: str, sample_rate: int, seconds: float) -> None:
    import av
    import numpy as np

    with av.open(str(path), "w") as container:
        stream = container.add_stream("pcm_s16le", rate=sample_rate, layout=layout)
        channels = stream.codec_context.layout.nb_channels
        samples = np.zeros((1, round(seconds * sample_rate) * channels), dtype=np.int16)
        frame = av.AudioFrame.from_ndarray(samples, format="s16", layout=layout)
        frame.sample_rate = sample_rate
        for packet in stream.encode(frame):
            container.mux(packet)
        for packet in stream.encode(None):
            container.mux(packet)


def _write_silent_video(path: Path) -> None:
    import av
    import numpy as np

    with av.open(str(path), "w") as container:
        stream = container.add_stream("mpeg4", rate=10)
        stream.width = 16
        stream.height = 16
        stream.pix_fmt = "yuv420p"
        for _ in range(10):
            frame = av.VideoFrame.from_ndarray(np.zeros((16, 16, 3), dtype=np.uint8), format="rgb24")
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode(None):
            container.mux(packet)


@pytest.fixture
def local_download(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Serve artifact values as local paths; the loader deletes what it downloads, so hand it a copy."""
    import shutil

    from modular_diffusion_nodes_library.utils import minimax_h3_ref2va_utils as utils_module

    def download(artifact: Any) -> Path:
        copy = tmp_path / f"download-{Path(artifact.value).name}"
        shutil.copyfile(artifact.value, copy)
        return copy

    monkeypatch.setattr(utils_module, "download_video_to_temp_file", download)


@pytest.mark.usefixtures("local_download")
@pytest.mark.parametrize("layout", ["mono", "stereo"])
def test_load_reference_audio_decodes_mono_and_stereo(tmp_path: Path, layout: str) -> None:
    path = tmp_path / f"{layout}.wav"
    _write_wav(path, layout=layout, sample_rate=44100, seconds=3.0)

    loaded = load_reference_audio(AudioUrlArtifact(value=str(path)))

    assert loaded.reference.sample_rate == 44100
    assert loaded.reference.audio.shape[0] == {"mono": 1, "stereo": 2}[layout]
    assert loaded.duration_seconds == pytest.approx(3.0, abs=0.05)


@pytest.mark.usefixtures("local_download")
def test_load_reference_audio_rejects_more_than_two_channels(tmp_path: Path) -> None:
    path = tmp_path / "quad.wav"
    _write_wav(path, layout="quad", sample_rate=44100, seconds=3.0)

    with pytest.raises(ValueError, match="has 4 channels; reference audio must be mono or stereo"):
        load_reference_audio(AudioUrlArtifact(value=str(path)))


@pytest.mark.usefixtures("local_download")
def test_load_reference_audio_rejects_a_video_without_a_soundtrack(tmp_path: Path) -> None:
    path = tmp_path / "silent.mp4"
    _write_silent_video(path)

    with pytest.raises(ValueError, match="has no audio stream"):
        load_reference_audio(AudioUrlArtifact(value=str(path)))

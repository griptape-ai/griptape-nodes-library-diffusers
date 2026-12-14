"""Lightweight helpers shared by MiniMax-H3 ref2va validation and execution."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from griptape.artifacts.video_url_artifact import VideoUrlArtifact

if TYPE_CHECKING:
    import torch  # type: ignore[reportMissingImports]
    from griptape.artifacts.audio_url_artifact import AudioUrlArtifact

from modular_diffusion_nodes_library.utils.audio_utils import resample_waveform
from modular_diffusion_nodes_library.utils.video_utils import download_video_to_temp_file


@dataclass(frozen=True)
class VideoTrimPlan:
    """Per-clip kept durations; ``None`` means the clip is dropped. Used for both video and audio references."""

    kept_seconds: tuple[float | None, ...]
    warning_message: str | None


@dataclass(frozen=True)
class LoadedReferenceVideo:
    """A decoded reference video with its source duration."""

    reference: Any
    duration_seconds: float


@dataclass(frozen=True)
class LoadedReferenceAudio:
    """A decoded reference soundtrack at its source sample rate, with its duration."""

    reference: Any
    duration_seconds: float


def plan_reference_video_trim(durations: list[float]) -> VideoTrimPlan:
    """Trim reference videos to a 15-second total, dropping clips from the end when needed."""
    return _plan_reference_trim(durations, "Video")


def plan_reference_audio_trim(durations: list[float]) -> VideoTrimPlan:
    """Trim reference audio clips to a 15-second total, dropping clips from the end when needed."""
    return _plan_reference_trim(durations, "Audio")


def _plan_reference_trim(durations: list[float], label: str) -> VideoTrimPlan:
    for index, duration in enumerate(durations, start=1):
        if duration < 2.0:
            raise ValueError(
                f"Attempted to validate MiniMax-H3 ref2va references. Failed because {label} {index} is "
                f"{duration:.1f} s; each reference {label.lower()} must be at least 2.0 s."
            )

    kept_seconds: list[float | None] = list(durations)
    total_duration = sum(durations)
    if total_duration <= 15.0:
        return VideoTrimPlan(kept_seconds=tuple(kept_seconds), warning_message=None)

    actions: list[str] = []
    while total_duration > 15.0:
        overflow = total_duration - 15.0
        last_index = next(index for index in range(len(kept_seconds) - 1, -1, -1) if kept_seconds[index] is not None)
        last_duration = kept_seconds[last_index]
        assert last_duration is not None

        if last_duration - overflow >= 2.0:
            trimmed_duration = last_duration - overflow
            kept_seconds[last_index] = trimmed_duration
            actions.append(f"{label} {last_index + 1} trimmed from {last_duration:.1f} s to {trimmed_duration:.1f} s.")
            total_duration = 15.0
        else:
            kept_seconds[last_index] = None
            actions.append(f"{label} {last_index + 1} ({last_duration:.1f} s) dropped.")
            total_duration -= last_duration

    warning_message = (
        f"Total reference {label.lower()} duration is {sum(durations):.1f} s, over the 15 s limit. " + " ".join(actions)
    )
    return VideoTrimPlan(kept_seconds=tuple(kept_seconds), warning_message=warning_message)


def _video_stream_duration_seconds(stream: Any, video_artifact: VideoUrlArtifact) -> float:
    frame_rate = stream.average_rate or stream.guessed_rate
    if stream.frames > 0 and frame_rate is not None and float(frame_rate) > 0:
        duration = stream.frames / float(frame_rate)
    elif stream.duration is not None and stream.time_base is not None:
        duration = float(stream.duration * stream.time_base)
    else:
        raise ValueError(
            f"Attempted to read MiniMax-H3 reference video duration. Failed because "
            f"'{video_artifact.value}' has no usable duration metadata."
        )
    return duration


def get_reference_video_duration_seconds(video_artifact: VideoUrlArtifact) -> float:
    """Read a conditioning video's duration from video-stream metadata only."""
    import av

    temporary_path: Path = download_video_to_temp_file(video_artifact)
    try:
        with av.open(str(temporary_path)) as container:
            if not container.streams.video:
                raise ValueError(
                    f"Attempted to read MiniMax-H3 reference video duration. Failed because "
                    f"'{video_artifact.value}' has no video stream."
                )
            duration = _video_stream_duration_seconds(container.streams.video[0], video_artifact)
    finally:
        temporary_path.unlink(missing_ok=True)

    return duration


def load_reference_video(video_artifact: VideoUrlArtifact) -> LoadedReferenceVideo:
    """Decode a reference video from the resolved artifact, returning its Diffusers reference and duration."""
    import av
    from diffusers.modular_pipelines.minimax_h3.references import MiniMaxH3VideoReference

    temporary_path: Path = download_video_to_temp_file(video_artifact)
    try:
        with av.open(str(temporary_path)) as container:
            if not container.streams.video:
                raise ValueError(
                    f"Attempted to load MiniMax-H3 reference video. Failed because "
                    f"'{video_artifact.value}' has no video stream."
                )
            duration = _video_stream_duration_seconds(container.streams.video[0], video_artifact)

        reference = MiniMaxH3VideoReference.from_file(temporary_path)
        reference.audio = None
        reference.sample_rate = None
    finally:
        temporary_path.unlink(missing_ok=True)

    return LoadedReferenceVideo(reference=reference, duration_seconds=duration)


def _download_audio_to_temp_file(audio_artifact: AudioUrlArtifact) -> Path:
    # The download only reads the URL, so an audio file or a video whose soundtrack is wanted both work.
    return download_video_to_temp_file(VideoUrlArtifact(value=audio_artifact.value))


def _audio_stream_duration_seconds(container: Any, audio_artifact: AudioUrlArtifact) -> float:
    if not container.streams.audio:
        raise ValueError(
            f"Attempted to read MiniMax-H3 reference audio. Failed because '{audio_artifact.value}' has no audio "
            "stream. A video connected in audio mode must have a soundtrack."
        )
    stream = container.streams.audio[0]
    if stream.duration is not None and stream.time_base is not None:
        duration = float(stream.duration * stream.time_base)
    elif container.duration is not None:
        # Container durations are in AV_TIME_BASE units (microseconds).
        duration = container.duration / 1_000_000
    else:
        raise ValueError(
            f"Attempted to read MiniMax-H3 reference audio duration. Failed because '{audio_artifact.value}' has "
            "no usable duration metadata."
        )
    return duration


def get_reference_audio_duration_seconds(audio_artifact: AudioUrlArtifact) -> float:
    """Read a conditioning audio clip's duration from audio-stream metadata only."""
    import av

    temporary_path = _download_audio_to_temp_file(audio_artifact)
    try:
        with av.open(str(temporary_path)) as container:
            duration = _audio_stream_duration_seconds(container, audio_artifact)
    finally:
        temporary_path.unlink(missing_ok=True)

    return duration


def load_reference_audio(audio_artifact: AudioUrlArtifact) -> LoadedReferenceAudio:
    """Decode a reference soundtrack at its source sample rate, returning its Diffusers reference and duration."""
    import av
    from diffusers.modular_pipelines.minimax_h3.references import MiniMaxH3AudioReference

    temporary_path = _download_audio_to_temp_file(audio_artifact)
    try:
        with av.open(str(temporary_path)) as container:
            duration = _audio_stream_duration_seconds(container, audio_artifact)
        reference = MiniMaxH3AudioReference.from_file(temporary_path)
    finally:
        temporary_path.unlink(missing_ok=True)

    channels = reference.audio.shape[0]
    if channels not in (1, 2):
        raise ValueError(
            f"Attempted to load MiniMax-H3 reference audio. Failed because '{audio_artifact.value}' has "
            f"{channels} channels; reference audio must be mono or stereo."
        )

    return LoadedReferenceAudio(reference=reference, duration_seconds=duration)


def to_stereo_at_rate(waveform: torch.Tensor, source_rate: int, target_rate: int) -> torch.Tensor:
    """Return a mono or stereo ``(channels, num_samples)`` waveform as stereo at ``target_rate`` Hz.

    Diffusers resamples a reference whose rate differs from the audio VAE's with `torchaudio`, which is not an
    execution dependency of this library, so references are handed over already at the VAE's rate.
    """
    stereo = waveform
    if stereo.shape[0] == 1:
        stereo = stereo.expand(2, -1).contiguous()
    if source_rate != target_rate:
        stereo = resample_waveform(stereo, source_rate, target_rate)
    return stereo

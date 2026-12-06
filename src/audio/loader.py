"""Audio file and byte-stream loading utilities with soundfile, PyAV, and librosa support."""

from __future__ import annotations

import io
import tempfile
from pathlib import Path
from typing import Tuple, Union

import librosa
import numpy as np
import soundfile as sf

from config.settings import AUDIO_CONFIG


class AudioLoadError(ValueError):
    """Raised when an audio file or stream cannot be decoded."""


def _decode_with_pyav(source: Union[str, Path, bytes]) -> Tuple[np.ndarray, int]:
    """Decode compressed/container audio (MP3, OGG, WEBM, M4A, MP4) via bundled PyAV."""
    import av

    container_arg = io.BytesIO(source) if isinstance(source, (bytes, bytearray)) else str(source)
    chunks = []
    sr = None
    with av.open(container_arg) as container:
        audio_streams = [s for s in container.streams if s.type == "audio"]
        if not audio_streams:
            raise AudioLoadError("No audio stream found in media container.")
        stream = audio_streams[0]
        resampler = av.AudioResampler(format="flt", layout="mono", rate=stream.rate or 16000)
        for frame in container.decode(stream):
            out_frames = resampler.resample(frame)
            if not isinstance(out_frames, list):
                out_frames = [out_frames]
            for f in out_frames:
                sr = int(f.sample_rate)
                arr = f.to_ndarray().reshape(-1).astype(np.float32)
                if arr.size:
                    chunks.append(arr)
    if not chunks or sr is None or sr <= 0:
        raise AudioLoadError("Decoded audio stream contains no samples.")
    return np.concatenate(chunks).astype(np.float32), int(sr)


def load_audio_file(
    path: Union[str, Path],
    target_sr: int | None = None,
    mono: bool = True,
) -> Tuple[np.ndarray, int, np.ndarray, int]:
    """Load an audio file safely, preserving the original audio for playback.

    Returns:
        (raw_audio, raw_sr, working_audio, working_sr)
    """
    audio_path = Path(path)
    if not audio_path.is_file():
        raise AudioLoadError(f"Audio file not found: {audio_path}")
    if audio_path.stat().st_size == 0:
        raise AudioLoadError(f"Audio file is empty (0 bytes): {audio_path.name}")

    ext = audio_path.suffix.lower()
    supported = AUDIO_CONFIG["supported_extensions"]
    if ext and ext not in supported:
        raise AudioLoadError(
            f"Unsupported audio format '{ext}'. Supported formats: {', '.join(supported)}"
        )

    raw_audio: np.ndarray
    raw_sr: int
    try:
        raw_audio, raw_sr = sf.read(str(audio_path), dtype="float32", always_2d=False)
    except Exception:
        try:
            raw_audio, raw_sr = _decode_with_pyav(audio_path)
        except Exception:
            try:
                raw_audio, raw_sr = librosa.load(str(audio_path), sr=None, mono=False)
                raw_audio = np.asarray(raw_audio, dtype=np.float32)
            except Exception as exc:
                raise AudioLoadError(
                    f"Could not decode audio file '{audio_path.name}'. "
                    "The file may be corrupt or in an unsupported codec."
                ) from exc

    if raw_audio is None or np.asarray(raw_audio).size == 0:
        raise AudioLoadError(f"Audio file '{audio_path.name}' contains no samples.")
    if raw_sr is None or int(raw_sr) <= 0:
        raise AudioLoadError(f"Invalid sample rate ({raw_sr}) in '{audio_path.name}'.")

    raw_sr = int(raw_sr)
    raw_audio = np.asarray(raw_audio, dtype=np.float32)

    working = _to_mono(raw_audio) if mono else raw_audio.copy()
    working_sr = raw_sr
    if target_sr is not None and working_sr != int(target_sr):
        working = librosa.resample(working, orig_sr=working_sr, target_sr=int(target_sr))
        working_sr = int(target_sr)

    return raw_audio, raw_sr, np.asarray(working, dtype=np.float32), working_sr


def load_audio_bytes(
    data: bytes,
    filename: str = "recording.wav",
    target_sr: int | None = None,
    mono: bool = True,
) -> Tuple[np.ndarray, int, np.ndarray, int]:
    """Load audio from raw bytes (e.g., Streamlit uploader or microphone input)."""
    if not data:
        raise AudioLoadError("Provided audio stream is empty (0 bytes).")

    suffix = Path(filename).suffix.lower() or ".wav"
    if suffix in (".wav", ".flac", ".ogg"):
        try:
            raw_audio, raw_sr = sf.read(io.BytesIO(data), dtype="float32", always_2d=False)
            raw_audio = np.asarray(raw_audio, dtype=np.float32)
            raw_sr = int(raw_sr)
            working = _to_mono(raw_audio) if mono else raw_audio.copy()
            working_sr = raw_sr
            if target_sr is not None and working_sr != int(target_sr):
                working = librosa.resample(working, orig_sr=working_sr, target_sr=int(target_sr))
                working_sr = int(target_sr)
            return raw_audio, raw_sr, np.asarray(working, dtype=np.float32), working_sr
        except Exception:
            pass

    # Try PyAV directly on bytes for browser WebM/Opus/MP4/MP3 streams
    try:
        raw_audio, raw_sr = _decode_with_pyav(data)
        working = _to_mono(raw_audio) if mono else raw_audio.copy()
        working_sr = raw_sr
        if target_sr is not None and working_sr != int(target_sr):
            working = librosa.resample(working, orig_sr=working_sr, target_sr=int(target_sr))
            working_sr = int(target_sr)
        return raw_audio, raw_sr, np.asarray(working, dtype=np.float32), working_sr
    except Exception:
        pass

    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
            tmp.write(data)
            tmp_path = Path(tmp.name)
        return load_audio_file(tmp_path, target_sr=target_sr, mono=mono)
    finally:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)


def _to_mono(audio: np.ndarray) -> np.ndarray:
    """Convert mono or multi-channel audio array (channels-last or channels-first) to 1-D mono."""
    arr = np.asarray(audio, dtype=np.float32)
    if arr.ndim == 1:
        return arr
    if arr.ndim == 2:
        if arr.shape[0] <= 8 and arr.shape[1] > arr.shape[0]:
            return np.mean(arr, axis=0, dtype=np.float32)
        return np.mean(arr, axis=1, dtype=np.float32)
    raise AudioLoadError(f"Unsupported audio array shape: {arr.shape}")

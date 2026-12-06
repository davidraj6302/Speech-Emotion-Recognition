"""Helpers for persisting temporary microphone recordings or uploads safely."""

from __future__ import annotations

import tempfile
from pathlib import Path

import soundfile as sf
import numpy as np


def save_uploaded_or_recorded_audio(data: bytes, filename: str = "recording.wav") -> Path:
    """Write uploaded/recorded bytes to a temporary file and return its Path."""
    suffix = Path(filename).suffix or ".wav"
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        tmp.write(data)
        return Path(tmp.name)


def write_wav_file(signal: np.ndarray, sample_rate: int, path: Path) -> Path:
    """Write a float32 waveform to a 16-bit PCM WAV file for ASR or playback."""
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), np.asarray(signal, dtype=np.float32), int(sample_rate), subtype="PCM_16")
    return path

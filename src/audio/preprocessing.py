"""Common, leakage-free audio preprocessing pipeline shared across training and inference."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Union

import librosa
import numpy as np

from config.settings import AUDIO_CONFIG
from src.audio.loader import _to_mono, load_audio_bytes, load_audio_file


class AudioValidationError(ValueError):
    """Raised when an audio signal fails validation (empty, silent, corrupt, or too short)."""


@dataclass
class ProcessedAudio:
    """Container holding raw playback audio, untrimmed ASR audio, and trimmed/normalized SER audio."""

    signal: np.ndarray
    sample_rate: int
    raw_signal: np.ndarray
    raw_sample_rate: int
    raw_duration_sec: float
    duration_sec: float
    was_trimmed: bool
    was_truncated: bool
    peak_before_norm: float
    rms_energy: float
    asr_signal: Optional[np.ndarray] = None
    warnings: List[str] = field(default_factory=list)
    source_path: Optional[str] = None


def validate_audio_array(
    y: np.ndarray,
    sr: int,
    min_duration_sec: float = AUDIO_CONFIG["min_duration_sec"],
    min_rms: float = AUDIO_CONFIG["min_rms_threshold"],
) -> np.ndarray:
    """Validate sample rate, finiteness, duration, and non-silence on a 1-D signal."""
    if sr is None or int(sr) <= 0:
        raise AudioValidationError(f"Invalid sample rate: {sr}. Must be a positive integer.")

    arr = np.asarray(y, dtype=np.float32)
    if arr.ndim != 1:
        arr = _to_mono(arr)

    if arr.size == 0:
        raise AudioValidationError("Audio is empty (0 samples).")

    if not np.all(np.isfinite(arr)):
        non_finite = int(np.sum(~np.isfinite(arr)))
        if non_finite == arr.size:
            raise AudioValidationError("Audio contains only NaN/Inf values.")
        arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)

    duration = float(len(arr)) / float(sr)
    if duration < float(min_duration_sec):
        raise AudioValidationError(
            f"Audio is too short ({duration:.2f} s). Minimum required duration is {min_duration_sec:.2f} s."
        )

    peak = float(np.max(np.abs(arr)))
    rms = float(np.sqrt(np.mean(np.square(arr, dtype=np.float64))))
    if peak <= 0.0 or rms < float(min_rms):
        raise AudioValidationError(
            "Audio appears completely silent or below minimum energy threshold."
        )

    return arr


def preprocess_audio_array(
    audio_array: np.ndarray,
    sample_rate: int,
    raw_audio: Optional[np.ndarray] = None,
    raw_sample_rate: Optional[int] = None,
    source_path: Optional[str] = None,
    target_sr: int = AUDIO_CONFIG["target_sr"],
    trim_silence: bool = AUDIO_CONFIG["trim_silence"],
    trim_top_db: float = AUDIO_CONFIG["trim_top_db"],
    peak_normalize: bool = AUDIO_CONFIG["peak_normalize"],
    min_duration_sec: float = AUDIO_CONFIG["min_duration_sec"],
    max_duration_sec: float = AUDIO_CONFIG["max_duration_sec"],
    truncate_long: bool = True,
) -> ProcessedAudio:
    """Standardize an in-memory audio array using the exact shared preprocessing config."""
    if sample_rate is None or int(sample_rate) <= 0:
        raise AudioValidationError(f"Invalid sample rate: {sample_rate}.")

    sr_in = int(sample_rate)
    arr_in = np.asarray(audio_array, dtype=np.float32)
    if arr_in.size == 0:
        raise AudioValidationError("Audio is empty (0 samples).")

    raw_sig = np.asarray(raw_audio if raw_audio is not None else arr_in, dtype=np.float32).copy()
    raw_sr = int(raw_sample_rate if raw_sample_rate is not None else sr_in)

    # Convert to mono
    y = _to_mono(arr_in)

    # Replace non-finite values if partial; reject if entirely non-finite
    warnings_list: List[str] = []
    if not np.all(np.isfinite(y)):
        non_finite = int(np.sum(~np.isfinite(y)))
        if non_finite == y.size:
            raise AudioValidationError("Audio contains only NaN or Inf values.")
        warnings_list.append(f"Replaced {non_finite} non-finite sample(s) with 0.0.")
        y = np.nan_to_num(y, nan=0.0, posinf=0.0, neginf=0.0)

    # Resample to target_sr
    if sr_in != int(target_sr):
        y = librosa.resample(y, orig_sr=sr_in, target_sr=int(target_sr))
        sr = int(target_sr)
    else:
        sr = sr_in

    raw_duration_sec = float(len(y)) / float(sr)

    # Check initial non-silence before trimming
    validate_audio_array(y, sr, min_duration_sec=min_duration_sec)

    # Handle unusually long recordings
    was_truncated = False
    max_samples = int(float(max_duration_sec) * sr)
    if max_duration_sec and len(y) > max_samples:
        if not truncate_long:
            raise AudioValidationError(
                f"Audio duration ({raw_duration_sec:.1f} s) exceeds maximum allowed ({max_duration_sec:.1f} s)."
            )
        y = y[:max_samples]
        was_truncated = True
        warnings_list.append(
            f"Recording exceeded {max_duration_sec:.0f} s ({raw_duration_sec:.1f} s) and was truncated."
        )

    # Preserve untrimmed 16 kHz mono signal for Speech-to-Text (gentle gain boost if very quiet)
    asr_sig = y.copy().astype(np.float32)
    asr_peak = float(np.max(np.abs(asr_sig)))
    if 0.0 < asr_peak < 0.25:
        asr_sig = (asr_sig / asr_peak * 0.8).astype(np.float32)

    # Trim leading/trailing silence for SER acoustic feature extraction
    was_trimmed = False
    if trim_silence:
        pre_len = len(y)
        y_trimmed, _ = librosa.effects.trim(y, top_db=trim_top_db)
        if len(y_trimmed) < int(float(min_duration_sec) * sr):
            raise AudioValidationError(
                "Speech segment after silence trimming is too short or silent. "
                f"Minimum active speech duration is {min_duration_sec:.2f} s."
            )
        was_trimmed = len(y_trimmed) < pre_len
        y = y_trimmed

    # Re-validate after trimming
    y = validate_audio_array(y, sr, min_duration_sec=min_duration_sec)

    # Safe peak normalization
    peak_before = float(np.max(np.abs(y)))
    if peak_normalize and peak_before > 0.0:
        y = (y / peak_before).astype(np.float32)

    rms_energy = float(np.sqrt(np.mean(np.square(y, dtype=np.float64))))
    duration_sec = float(len(y)) / float(sr)

    return ProcessedAudio(
        signal=np.asarray(y, dtype=np.float32),
        sample_rate=sr,
        raw_signal=raw_sig,
        raw_sample_rate=raw_sr,
        raw_duration_sec=raw_duration_sec,
        duration_sec=duration_sec,
        was_trimmed=was_trimmed,
        was_truncated=was_truncated,
        peak_before_norm=peak_before,
        rms_energy=rms_energy,
        asr_signal=asr_sig,
        warnings=warnings_list,
        source_path=source_path,
    )


def preprocess_audio(
    audio_path: Optional[Union[str, Path]] = None,
    audio_bytes: Optional[bytes] = None,
    filename: str = "recording.wav",
    audio_array: Optional[np.ndarray] = None,
    sample_rate: Optional[int] = None,
    **kwargs,
) -> ProcessedAudio:
    """Load and preprocess audio from a file path, byte buffer, or numpy array."""
    if audio_path is not None:
        raw_sig, raw_sr, working, working_sr = load_audio_file(
            audio_path,
            target_sr=kwargs.get("target_sr", AUDIO_CONFIG["target_sr"]),
            mono=True,
        )
        return preprocess_audio_array(
            audio_array=working,
            sample_rate=working_sr,
            raw_audio=raw_sig,
            raw_sample_rate=raw_sr,
            source_path=str(audio_path),
            **kwargs,
        )
    if audio_bytes is not None:
        raw_sig, raw_sr, working, working_sr = load_audio_bytes(
            audio_bytes,
            filename=filename,
            target_sr=kwargs.get("target_sr", AUDIO_CONFIG["target_sr"]),
            mono=True,
        )
        return preprocess_audio_array(
            audio_array=working,
            sample_rate=working_sr,
            raw_audio=raw_sig,
            raw_sample_rate=raw_sr,
            source_path=filename,
            **kwargs,
        )
    if audio_array is not None:
        if sample_rate is None:
            raise AudioValidationError("sample_rate is required when passing audio_array.")
        return preprocess_audio_array(
            audio_array=audio_array,
            sample_rate=sample_rate,
            **kwargs,
        )
    raise AudioValidationError("Provide one of audio_path, audio_bytes, or audio_array.")

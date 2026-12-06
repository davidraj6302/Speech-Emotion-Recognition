"""MFCC feature extractors (13-dim static, 39-dim MFCC+Delta+Delta-Delta, and legacy 893-dim)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import librosa
import numpy as np

from config.settings import LEGACY_893_CONFIG, MFCC_CONFIG
from src.audio.preprocessing import ProcessedAudio, preprocess_audio
from src.features.feature_statistics import DEFAULT_POOLING_STATS, pool_frame_features
from src_features import extract_features as _legacy_extract_893

FEATURE_CONFIG_STATIC_13 = "mfcc_static_13"
FEATURE_CONFIG_MFCC_39 = "mfcc_39"
FEATURE_CONFIG_LEGACY_893 = "legacy_893"


def _compute_static_mfcc_matrix(
    y: np.ndarray,
    sr: int,
    cfg: Dict[str, Any] = MFCC_CONFIG,
) -> np.ndarray:
    """Compute static MFCC matrix of shape (n_mfcc, n_frames) using consistent settings."""
    sig = np.asarray(y, dtype=np.float32)
    if sig.ndim != 1 or sig.size == 0:
        raise ValueError("Input audio must be a non-empty 1-D array.")

    n_fft = int(cfg["n_fft"])
    # Ensure center-padded STFT works cleanly even on very short clips
    mfcc = librosa.feature.mfcc(
        y=sig,
        sr=int(sr),
        n_mfcc=int(cfg["n_mfcc"]),
        n_fft=n_fft,
        hop_length=int(cfg["hop_length"]),
        win_length=int(cfg["win_length"]),
        window=str(cfg["window"]),
        n_mels=int(cfg["n_mels"]),
        fmin=float(cfg["fmin"]),
        fmax=min(float(cfg["fmax"]), float(sr) / 2.0),
        htk=bool(cfg["htk"]),
    )
    return np.nan_to_num(mfcc, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


def _safe_delta(matrix: np.ndarray, order: int, width: int, mode: str = "nearest") -> np.ndarray:
    """Compute librosa delta safely even when the utterance has fewer than `width` frames."""
    n_frames = matrix.shape[1]
    if n_frames == 0:
        raise ValueError("Cannot compute delta on 0 frames.")

    if n_frames < 3:
        pad_needed = 3 - n_frames
        padded = np.pad(matrix, ((0, 0), (0, pad_needed)), mode="edge")
        d = librosa.feature.delta(padded, width=3, order=order, mode=mode)
        return np.nan_to_num(d[:, :n_frames], nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)

    eff_width = min(int(width), n_frames)
    if eff_width % 2 == 0:
        eff_width -= 1
    eff_width = max(3, eff_width)
    d = librosa.feature.delta(matrix, width=eff_width, order=order, mode=mode)
    return np.nan_to_num(d, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


def _resolve_signal(
    audio: Optional[Union[ProcessedAudio, np.ndarray]] = None,
    sample_rate: Optional[int] = None,
    audio_path: Optional[Union[str, Path]] = None,
    run_preprocessing: bool = True,
) -> Tuple[np.ndarray, int]:
    """Resolve input into a standardized (signal, sample_rate) tuple."""
    if isinstance(audio, ProcessedAudio):
        return audio.signal, audio.sample_rate
    if audio_path is not None:
        if run_preprocessing:
            proc = preprocess_audio(audio_path=audio_path)
            return proc.signal, proc.sample_rate
        proc = preprocess_audio(audio_path=audio_path, trim_silence=False, peak_normalize=False)
        return proc.signal, proc.sample_rate
    if audio is not None:
        sr = int(sample_rate or MFCC_CONFIG["sample_rate"])
        if run_preprocessing:
            proc = preprocess_audio(audio_array=audio, sample_rate=sr)
            return proc.signal, proc.sample_rate
        arr = np.nan_to_num(np.asarray(audio, dtype=np.float32).squeeze())
        return arr, sr
    raise ValueError("Provide either audio, audio_path, or ProcessedAudio.")


def extract_mfcc_static_13(
    audio: Optional[Union[ProcessedAudio, np.ndarray]] = None,
    sample_rate: Optional[int] = None,
    audio_path: Optional[Union[str, Path]] = None,
    run_preprocessing: bool = True,
) -> np.ndarray:
    """Extract 13-dimensional static MFCC frame matrix of shape (n_frames, 13)."""
    y, sr = _resolve_signal(audio, sample_rate, audio_path, run_preprocessing)
    mfcc = _compute_static_mfcc_matrix(y, sr)  # (13, n_frames)
    frames = mfcc.T.astype(np.float32)  # (n_frames, 13)
    if frames.shape[1] != 13:
        raise RuntimeError(f"Expected 13 static MFCC dimensions, got {frames.shape[1]}.")
    if not np.all(np.isfinite(frames)):
        raise RuntimeError("Non-finite values encountered in static 13-dim MFCC output.")
    return frames


def extract_mfcc_39(
    audio: Optional[Union[ProcessedAudio, np.ndarray]] = None,
    sample_rate: Optional[int] = None,
    audio_path: Optional[Union[str, Path]] = None,
    run_preprocessing: bool = True,
) -> np.ndarray:
    """Extract 39-dimensional MFCC frame matrix (13 static + 13 delta + 13 delta2).

    Concatenation order per frame: [mfcc_0..12, delta_0..12, delta2_0..12].
    Returns float32 array of shape (n_frames, 39).
    """
    y, sr = _resolve_signal(audio, sample_rate, audio_path, run_preprocessing)
    mfcc = _compute_static_mfcc_matrix(y, sr)  # (13, n_frames)
    width = int(MFCC_CONFIG["delta_width"])
    mode = str(MFCC_CONFIG["delta_mode"])

    delta1 = _safe_delta(mfcc, order=1, width=width, mode=mode)
    delta2 = _safe_delta(mfcc, order=2, width=width, mode=mode)

    combined = np.vstack([mfcc, delta1, delta2]).T.astype(np.float32)  # (n_frames, 39)
    if combined.shape[1] != 39:
        raise RuntimeError(f"Expected 39 MFCC dimensions, got {combined.shape[1]}.")
    if not np.all(np.isfinite(combined)):
        raise RuntimeError("Non-finite values encountered in 39-dim MFCC output.")
    return combined


def extract_pooled_static_13(
    audio: Optional[Union[ProcessedAudio, np.ndarray]] = None,
    sample_rate: Optional[int] = None,
    audio_path: Optional[Union[str, Path]] = None,
    stats: tuple[str, ...] = DEFAULT_POOLING_STATS,
    run_preprocessing: bool = True,
) -> np.ndarray:
    """Extract utterance-level pooled vector from 13-dim static MFCCs (13 * len(stats) = 65 dims)."""
    frames = extract_mfcc_static_13(
        audio=audio,
        sample_rate=sample_rate,
        audio_path=audio_path,
        run_preprocessing=run_preprocessing,
    )
    return pool_frame_features(frames, stats=stats)


def extract_pooled_mfcc_39(
    audio: Optional[Union[ProcessedAudio, np.ndarray]] = None,
    sample_rate: Optional[int] = None,
    audio_path: Optional[Union[str, Path]] = None,
    stats: tuple[str, ...] = DEFAULT_POOLING_STATS,
    run_preprocessing: bool = True,
) -> np.ndarray:
    """Extract utterance-level pooled vector from 39-dim MFCCs (39 * len(stats) = 195 dims)."""
    frames = extract_mfcc_39(
        audio=audio,
        sample_rate=sample_rate,
        audio_path=audio_path,
        run_preprocessing=run_preprocessing,
    )
    return pool_frame_features(frames, stats=stats)


def extract_legacy_893(
    audio: Optional[Union[ProcessedAudio, np.ndarray]] = None,
    sample_rate: Optional[int] = None,
    audio_path: Optional[Union[str, Path]] = None,
) -> np.ndarray:
    """Preserve exact compatibility with the original 893-dimensional feature extractor."""
    if isinstance(audio, ProcessedAudio):
        return _legacy_extract_893(audio_array=audio.raw_signal, sample_rate=audio.raw_sample_rate)
    if audio_path is not None:
        return _legacy_extract_893(audio_path=audio_path)
    if audio is not None:
        return _legacy_extract_893(audio_array=audio, sample_rate=sample_rate or 16000)
    raise ValueError("Provide audio, audio_path, or ProcessedAudio.")


def extract_features_for_config(
    config_name: str,
    audio: Optional[Union[ProcessedAudio, np.ndarray]] = None,
    sample_rate: Optional[int] = None,
    audio_path: Optional[Union[str, Path]] = None,
    pooled: bool = True,
) -> np.ndarray:
    """Unified dispatcher for static_13, mfcc_39, and legacy_893 feature extraction."""
    if config_name == FEATURE_CONFIG_STATIC_13:
        if pooled:
            return extract_pooled_static_13(audio=audio, sample_rate=sample_rate, audio_path=audio_path)
        return extract_mfcc_static_13(audio=audio, sample_rate=sample_rate, audio_path=audio_path)
    if config_name == FEATURE_CONFIG_MFCC_39:
        if pooled:
            return extract_pooled_mfcc_39(audio=audio, sample_rate=sample_rate, audio_path=audio_path)
        return extract_mfcc_39(audio=audio, sample_rate=sample_rate, audio_path=audio_path)
    if config_name == FEATURE_CONFIG_LEGACY_893:
        return extract_legacy_893(audio=audio, sample_rate=sample_rate, audio_path=audio_path)
    raise ValueError(f"Unknown feature configuration: {config_name!r}")


def get_feature_metadata(config_name: str) -> Dict[str, Any]:
    """Return full, reproducible metadata describing a feature extraction configuration."""
    if config_name == FEATURE_CONFIG_STATIC_13:
        n_stats = len(DEFAULT_POOLING_STATS)
        return {
            "config_name": FEATURE_CONFIG_STATIC_13,
            "sample_rate": MFCC_CONFIG["sample_rate"],
            "n_mfcc": MFCC_CONFIG["n_mfcc"],
            "n_fft": MFCC_CONFIG["n_fft"],
            "hop_length": MFCC_CONFIG["hop_length"],
            "win_length": MFCC_CONFIG["win_length"],
            "window": MFCC_CONFIG["window"],
            "n_mels": MFCC_CONFIG["n_mels"],
            "fmin": MFCC_CONFIG["fmin"],
            "fmax": MFCC_CONFIG["fmax"],
            "feature_order": ["mfcc_0..12"],
            "delta_params": None,
            "normalization": "audio_peak_normalization_before_stft_plus_train_only_standard_scaler",
            "frame_dim": 13,
            "pooling_stats": list(DEFAULT_POOLING_STATS),
            "pooled_dim": 13 * n_stats,
        }
    if config_name == FEATURE_CONFIG_MFCC_39:
        n_stats = len(DEFAULT_POOLING_STATS)
        return {
            "config_name": FEATURE_CONFIG_MFCC_39,
            "sample_rate": MFCC_CONFIG["sample_rate"],
            "n_mfcc": MFCC_CONFIG["n_mfcc"],
            "n_fft": MFCC_CONFIG["n_fft"],
            "hop_length": MFCC_CONFIG["hop_length"],
            "win_length": MFCC_CONFIG["win_length"],
            "window": MFCC_CONFIG["window"],
            "n_mels": MFCC_CONFIG["n_mels"],
            "fmin": MFCC_CONFIG["fmin"],
            "fmax": MFCC_CONFIG["fmax"],
            "feature_order": ["mfcc_0..12", "delta_mfcc_0..12", "delta2_mfcc_0..12"],
            "delta_params": {
                "orders": [1, 2],
                "width": MFCC_CONFIG["delta_width"],
                "mode": MFCC_CONFIG["delta_mode"],
                "short_audio_handling": "adaptive_odd_width_or_edge_pad",
            },
            "normalization": "audio_peak_normalization_before_stft_plus_train_only_standard_scaler",
            "frame_dim": 39,
            "pooling_stats": list(DEFAULT_POOLING_STATS),
            "pooled_dim": 39 * n_stats,
        }
    if config_name == FEATURE_CONFIG_LEGACY_893:
        return dict(LEGACY_893_CONFIG)
    raise ValueError(f"Unknown feature configuration: {config_name!r}")


def save_feature_metadata(output_path: Union[str, Path], config_name: str) -> Path:
    """Save feature configuration metadata as JSON."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    meta = get_feature_metadata(config_name)
    path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return path

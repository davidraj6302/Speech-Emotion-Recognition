"""Centralized project paths, seeds, audio preprocessing, and feature extraction settings."""

from pathlib import Path

# Root directories
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
EMODB_DIR = DATA_DIR / "emodb"
CUSTOM_AUDIO_DIR = DATA_DIR / "custom_audio"
CUSTOM_AUDIO_CSV = CUSTOM_AUDIO_DIR / "labels.csv"
NEUTRAL_EXTRA_DIR = DATA_DIR / "neutral_speech"

MODELS_DIR = PROJECT_ROOT / "models"
LEGACY_MODELS_DIR = MODELS_DIR
NEW_MODELS_DIR = MODELS_DIR / "new_models"
WHISPER_CACHE_DIR = MODELS_DIR / "whisper_cache"

EXPERIMENTS_DIR = PROJECT_ROOT / "experiments"
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
METRICS_DIR = REPORTS_DIR / "metrics"

# Reproducibility
RANDOM_SEED = 42

# Speaker-disjoint validation split for Berlin EmoDB training speakers:
# EmoDB train speakers are: 03, 08, 09, 10, 11, 13 (test speakers: 12, 14, 15, 16).
# Speaker 13 has all 7 emotion classes (>= 5 utterances per class, 61 total = 20.1% of 304),
# ensuring both train_sub (243 utterances, 5 speakers) and val (61 utterances, 1 speaker)
# contain all 7 EmoDB classes with zero speaker leakage.
EMODB_VAL_SPEAKERS = ("13",)

# Audio preprocessing parameters (shared identically across training and inference)
AUDIO_CONFIG = {
    "target_sr": 16000,
    "mono": True,
    "trim_silence": True,
    "trim_top_db": 30,
    "peak_normalize": True,
    "min_duration_sec": 0.25,
    "max_duration_sec": 60.0,
    "min_rms_threshold": 1e-6,
    "supported_extensions": (".wav", ".flac", ".mp3", ".ogg", ".m4a", ".webm"),
}

# MFCC extraction parameters (for 13-dim static and 39-dim MFCC+Delta+Delta-Delta)
MFCC_CONFIG = {
    "sample_rate": 16000,
    "n_mfcc": 13,
    "n_fft": 512,
    "hop_length": 160,
    "win_length": 400,
    "window": "hann",
    "n_mels": 40,
    "fmin": 20.0,
    "fmax": 8000.0,
    "delta_width": 9,
    "delta_mode": "nearest",
    "htk": False,
    "feature_order_13": ["mfcc_0..12"],
    "feature_order_39": ["mfcc_0..12", "delta_mfcc_0..12", "delta2_mfcc_0..12"],
    "pooling_stats": ["mean", "std", "median", "p10", "p90"],
}

# Legacy 893-dim feature configuration metadata
LEGACY_893_CONFIG = {
    "name": "legacy_893",
    "sample_rate": 16000,
    "n_mfcc": 40,
    "n_fft": 1024,
    "hop_length": 256,
    "n_mels": 40,
    "feature_dim": 893,
}

# Speech-to-Text defaults
STT_CONFIG = {
    "backend": "faster-whisper",
    "default_model_size": "small",
    "device": "cpu",
    "compute_type": "int8",
    "cache_dir": str(WHISPER_CACHE_DIR),
}


def ensure_project_dirs() -> None:
    """Create standard output directories without touching existing data or legacy models."""
    for d in (
        NEW_MODELS_DIR,
        WHISPER_CACHE_DIR,
        EXPERIMENTS_DIR,
        REPORTS_DIR,
        FIGURES_DIR,
        METRICS_DIR,
    ):
        d.mkdir(parents=True, exist_ok=True)

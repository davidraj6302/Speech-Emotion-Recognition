"""MFCC feature extraction and utterance-level statistical pooling."""

from src.features.feature_statistics import (
    DEFAULT_POOLING_STATS,
    pool_frame_features,
    pooled_feature_names,
)
from src.features.mfcc_extractor import (
    FEATURE_CONFIG_STATIC_13,
    FEATURE_CONFIG_MFCC_39,
    FEATURE_CONFIG_LEGACY_893,
    extract_mfcc_static_13,
    extract_mfcc_39,
    extract_pooled_static_13,
    extract_pooled_mfcc_39,
    extract_legacy_893,
    extract_features_for_config,
    get_feature_metadata,
    save_feature_metadata,
)

__all__ = [
    "DEFAULT_POOLING_STATS",
    "pool_frame_features",
    "pooled_feature_names",
    "FEATURE_CONFIG_STATIC_13",
    "FEATURE_CONFIG_MFCC_39",
    "FEATURE_CONFIG_LEGACY_893",
    "extract_mfcc_static_13",
    "extract_mfcc_39",
    "extract_pooled_static_13",
    "extract_pooled_mfcc_39",
    "extract_legacy_893",
    "extract_features_for_config",
    "get_feature_metadata",
    "save_feature_metadata",
]

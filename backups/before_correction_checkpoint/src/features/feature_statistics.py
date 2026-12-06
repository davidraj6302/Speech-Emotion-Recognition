"""Utterance-level statistical pooling over frame-wise acoustic feature matrices."""

from __future__ import annotations

from typing import Iterable, List, Sequence

import numpy as np

DEFAULT_POOLING_STATS: tuple[str, ...] = ("mean", "std", "median", "p10", "p90")


def pool_frame_features(
    frame_matrix: np.ndarray,
    stats: Sequence[str] = DEFAULT_POOLING_STATS,
) -> np.ndarray:
    """Aggregate a (n_frames, n_features) matrix into a fixed-length 1-D vector.

    For each feature dimension j in 0..n_features-1, computes the requested
    summary statistics in order and concatenates them.
    """
    mat = np.asarray(frame_matrix, dtype=np.float64)
    if mat.ndim != 2 or mat.shape[0] == 0 or mat.shape[1] == 0:
        raise ValueError(f"Expected non-empty 2-D matrix (n_frames, n_features), got {mat.shape}.")

    # Guard against isolated non-finite frame entries
    if not np.all(np.isfinite(mat)):
        mat = np.nan_to_num(mat, nan=0.0, posinf=0.0, neginf=0.0)

    stat_map = {
        "mean": lambda x: np.mean(x, axis=0),
        "std": lambda x: np.std(x, axis=0),
        "median": lambda x: np.median(x, axis=0),
        "p10": lambda x: np.percentile(x, 10, axis=0),
        "p90": lambda x: np.percentile(x, 90, axis=0),
        "min": lambda x: np.min(x, axis=0),
        "max": lambda x: np.max(x, axis=0),
    }

    chunks: List[np.ndarray] = []
    for stat_name in stats:
        if stat_name not in stat_map:
            raise ValueError(f"Unsupported pooling statistic: {stat_name!r}")
        chunks.append(np.asarray(stat_map[stat_name](mat), dtype=np.float32))

    # Interleave per-feature stats [f0_mean, f0_std, ..., f1_mean, ...]
    stacked = np.vstack(chunks)  # shape: (len(stats), n_features)
    pooled = stacked.T.reshape(-1)
    return np.nan_to_num(pooled, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


def pooled_feature_names(
    base_names: Iterable[str],
    stats: Sequence[str] = DEFAULT_POOLING_STATS,
) -> List[str]:
    """Return ordered feature names matching pool_frame_features output."""
    names: List[str] = []
    for base in base_names:
        for stat in stats:
            names.append(f"{base}_{stat}")
    return names

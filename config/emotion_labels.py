"""Emotion label definitions, dataset mappings, and schema validation utilities."""

from typing import Dict, List, Optional

# Canonical 7 target emotions requested by the project specification
TARGET_SEVEN_EMOTIONS: List[str] = [
    "Neutral",
    "Happy",
    "Sad",
    "Angry",
    "Fear",
    "Disgust",
    "Surprise",
]

# Dataset-specific raw labels -> unified display/internal label schema
RAW_TO_UNIFIED_LABEL: Dict[str, str] = {
    "neutral": "Neutral",
    "happiness": "Happy",
    "happy": "Happy",
    "sadness": "Sad",
    "sad": "Sad",
    "anger": "Angry",
    "angry": "Angry",
    "fear": "Fear",
    "disgust": "Disgust",
    "boredom": "Boredom",  # EmoDB-specific; preserved honestly, not mapped to Surprise
    "surprise": "Surprise",
    "surprised": "Surprise",
}

UNIFIED_TO_EMODB_RAW: Dict[str, str] = {
    "Angry": "anger",
    "Boredom": "boredom",
    "Disgust": "disgust",
    "Fear": "fear",
    "Happy": "happiness",
    "Neutral": "neutral",
    "Sad": "sadness",
}

EMODB_CLASSES_RAW: List[str] = [
    "anger",
    "boredom",
    "disgust",
    "fear",
    "happiness",
    "neutral",
    "sadness",
]

EMODB_CLASSES_UNIFIED: List[str] = [
    "Angry",
    "Boredom",
    "Disgust",
    "Fear",
    "Happy",
    "Neutral",
    "Sad",
]

CUSTOM_ENGLISH_CLASSES_RAW: List[str] = ["anger", "happiness", "sadness"]
CUSTOM_ENGLISH_CLASSES_UNIFIED: List[str] = ["Angry", "Happy", "Sad"]


def normalize_emotion_label(raw_label: str) -> str:
    """Map a dataset-specific label string into the unified schema.

    Preserves EmoDB 'boredom' as 'Boredom' rather than fabricating 'Surprise'.
    Raises ValueError for unknown or empty labels.
    """
    if raw_label is None:
        raise ValueError("Emotion label is None.")
    key = str(raw_label).strip().lower()
    if not key:
        raise ValueError("Emotion label is empty.")
    if key not in RAW_TO_UNIFIED_LABEL:
        raise ValueError(f"Unknown emotion label: {raw_label!r}")
    return RAW_TO_UNIFIED_LABEL[key]


def missing_target_emotions(present_labels: List[str]) -> List[str]:
    """Return which of the 7 target emotions are absent from present_labels."""
    present_set = {normalize_emotion_label(lbl) for lbl in present_labels}
    return [lbl for lbl in TARGET_SEVEN_EMOTIONS if lbl not in present_set]


def describe_class_coverage(present_labels: List[str]) -> Dict[str, object]:
    """Summarize class coverage against the 7-emotion target schema."""
    normalized = sorted({normalize_emotion_label(lbl) for lbl in present_labels})
    missing = missing_target_emotions(normalized)
    extra = [lbl for lbl in normalized if lbl not in TARGET_SEVEN_EMOTIONS]
    return {
        "num_classes": len(normalized),
        "classes": normalized,
        "missing_from_target_seven": missing,
        "dataset_specific_classes": extra,
        "is_full_seven_target": len(missing) == 0 and len(normalized) >= 7,
    }

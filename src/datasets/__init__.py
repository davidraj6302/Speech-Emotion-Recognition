"""Dataset loading, speaker-disjoint splitting, and validation utilities."""

from src.datasets.manager import (
    SampleRecord,
    load_emodb_records,
    load_custom_english_records,
    load_neutral_dataset,
    save_split_manifest,
)
from src.datasets.validation import validate_dataset_records, generate_dataset_summary_report

__all__ = [
    "SampleRecord",
    "load_emodb_records",
    "load_custom_english_records",
    "load_neutral_dataset",
    "save_split_manifest",
    "validate_dataset_records",
    "generate_dataset_summary_report",
]

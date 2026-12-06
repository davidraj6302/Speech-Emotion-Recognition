"""CLI command: python -m src.training.validate_dataset"""

from __future__ import annotations

import sys

from config.settings import ensure_project_dirs
from src.datasets.manager import (
    load_custom_english_records,
    load_emodb_records,
    save_split_manifest,
)
from src.datasets.validation import generate_dataset_summary_report, validate_dataset_records


def main() -> int:
    ensure_project_dirs()
    print("Validating Berlin EmoDB and Custom English datasets...")

    emodb_records = load_emodb_records()
    custom_records = load_custom_english_records()

    save_split_manifest(emodb_records, manifest_name="emodb_split_manifest")
    save_split_manifest(custom_records, manifest_name="custom_english_manifest")

    emodb_report = validate_dataset_records(emodb_records, check_audio_decode=True)
    custom_report = validate_dataset_records(custom_records, check_audio_decode=True)

    generate_dataset_summary_report(
        emodb_report=emodb_report,
        custom_report=custom_report,
        emodb_records=emodb_records,
        custom_records=custom_records,
    )

    print(
        f"EmoDB: {emodb_report['total_records']} records | valid={emodb_report['is_valid']} | "
        f"speaker_overlaps={emodb_report['speaker_overlaps']}"
    )
    print("EmoDB split class counts:", emodb_report["split_class_counts"])
    print(
        f"Custom English: {custom_report['total_records']} records | valid={custom_report['is_valid']} | "
        f"classes={custom_report['class_counts']}"
    )
    print("Saved reports/dataset_summary.md and reports/metrics/dataset_validation.json")

    if not emodb_report["is_valid"] or not custom_report["is_valid"]:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())

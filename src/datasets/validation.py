"""Dataset integrity, leakage prevention, and audio quality validation."""

from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Sequence

import pandas as pd

from config.emotion_labels import describe_class_coverage
from config.settings import METRICS_DIR, REPORTS_DIR
from src.audio.preprocessing import preprocess_audio
from src.datasets.manager import SampleRecord, records_to_dataframe


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def validate_dataset_records(
    records: Sequence[SampleRecord],
    check_audio_decode: bool = True,
) -> Dict[str, Any]:
    """Validate missing files, labels, duplicate paths/contents, invalid audio, imbalance, and speaker leakage."""
    missing_files: List[str] = []
    missing_labels: List[str] = []
    invalid_audio: List[Dict[str, str]] = []
    seen_paths: Dict[str, List[str]] = defaultdict(list)
    seen_hashes: Dict[str, List[str]] = defaultdict(list)
    durations: List[float] = []

    for rec in records:
        p = Path(rec.filepath)
        if not rec.emotion or not rec.raw_label:
            missing_labels.append(rec.sample_id)

        norm_path = str(p.resolve())
        seen_paths[norm_path].append(rec.split)

        if not p.is_file():
            missing_files.append(rec.filepath)
            continue

        file_hash = _file_sha256(p)
        seen_hashes[file_hash].append(f"{rec.split}:{p.name}")

        if check_audio_decode:
            try:
                proc = preprocess_audio(audio_path=p)
                durations.append(proc.duration_sec)
            except Exception as exc:
                invalid_audio.append({"filepath": str(p), "error": str(exc)})

    duplicate_paths = {k: v for k, v in seen_paths.items() if len(v) > 1}
    duplicate_recordings = {k: v for k, v in seen_hashes.items() if len(v) > 1}

    df = records_to_dataframe(records)
    split_speakers: Dict[str, set] = {}
    if not df.empty:
        for split_name, grp in df.groupby("split"):
            speakers = {str(s) for s in grp["speaker_id"].unique() if str(s) != "unknown"}
            split_speakers[str(split_name)] = speakers

    speaker_overlaps: Dict[str, List[str]] = {}
    split_names = sorted(split_speakers.keys())
    for i in range(len(split_names)):
        for j in range(i + 1, len(split_names)):
            s1, s2 = split_names[i], split_names[j]
            overlap = sorted(split_speakers[s1].intersection(split_speakers[s2]))
            if overlap:
                speaker_overlaps[f"{s1}_vs_{s2}"] = overlap

    class_counts = df["emotion"].value_counts().sort_index().to_dict() if not df.empty else {}
    imbalance_ratio = (
        round(float(max(class_counts.values())) / float(max(1, min(class_counts.values()))), 3)
        if class_counts
        else 0.0
    )

    split_class_counts = {}
    if not df.empty:
        for split_name, grp in df.groupby("split"):
            split_class_counts[str(split_name)] = grp["emotion"].value_counts().sort_index().to_dict()

    is_valid = (
        len(missing_files) == 0
        and len(missing_labels) == 0
        and len(duplicate_paths) == 0
        and len(duplicate_recordings) == 0
        and len(invalid_audio) == 0
        and len(speaker_overlaps) == 0
    )

    return {
        "total_records": len(records),
        "is_valid": is_valid,
        "missing_files": missing_files,
        "missing_labels": missing_labels,
        "duplicate_paths": duplicate_paths,
        "duplicate_recordings": duplicate_recordings,
        "invalid_audio": invalid_audio,
        "speaker_overlaps": speaker_overlaps,
        "class_counts": class_counts,
        "split_class_counts": split_class_counts,
        "imbalance_ratio_max_min": imbalance_ratio,
        "class_coverage": describe_class_coverage(df["emotion"].tolist()) if not df.empty else {},
        "duration_stats_sec": {
            "count": len(durations),
            "min": round(min(durations), 3) if durations else None,
            "mean": round(sum(durations) / len(durations), 3) if durations else None,
            "max": round(max(durations), 3) if durations else None,
        },
    }


def generate_dataset_summary_report(
    emodb_report: Dict[str, Any],
    custom_report: Dict[str, Any],
    emodb_records: Sequence[SampleRecord],
    custom_records: Sequence[SampleRecord],
    md_path: Path = REPORTS_DIR / "dataset_summary.md",
    json_path: Path = METRICS_DIR / "dataset_validation.json",
) -> None:
    """Write dataset validation JSON and human-readable Markdown summary."""
    json_path.parent.mkdir(parents=True, exist_ok=True)
    md_path.parent.mkdir(parents=True, exist_ok=True)

    payload = {
        "emodb": emodb_report,
        "custom_english": custom_report,
    }
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    emodb_df = records_to_dataframe(emodb_records)
    custom_df = records_to_dataframe(custom_records)

    lines = [
        "# Dataset Validation & Split Summary Report",
        "",
        "## 1. Berlin EmoDB (German Acted Emotional Speech)",
        f"- **Validation status:** {'PASSED' if emodb_report['is_valid'] else 'ISSUES FOUND'}",
        f"- **Total recordings:** {emodb_report['total_records']}",
        f"- **Missing files:** {len(emodb_report['missing_files'])}",
        f"- **Duplicate paths / hashes:** {len(emodb_report['duplicate_paths'])} / {len(emodb_report['duplicate_recordings'])}",
        f"- **Invalid audio files:** {len(emodb_report['invalid_audio'])}",
        f"- **Speaker overlaps across splits:** {emodb_report['speaker_overlaps'] or 'None (strictly speaker-disjoint)'}",
        f"- **Class imbalance ratio (max/min):** {emodb_report['imbalance_ratio_max_min']}",
        f"- **Active speech duration after trimming (s):** {emodb_report['duration_stats_sec']}",
        f"- **Classes missing from 7-emotion target schema:** {emodb_report['class_coverage'].get('missing_from_target_seven', [])} (EmoDB includes `Boredom` instead of `Surprise`).",
        "",
        "### EmoDB Split & Speaker Breakdown",
        "",
    ]

    if not emodb_df.empty:
        ct = pd.crosstab(emodb_df["split"], emodb_df["emotion"], margins=True)
        lines.append("```text")
        lines.append(ct.to_string())
        lines.append("```")
        lines.append("")
        for split_name in ("train", "val", "test"):
            sp = sorted(emodb_df.loc[emodb_df["split"] == split_name, "speaker_id"].unique().tolist())
            lines.append(f"- **{split_name}** speakers ({len(sp)}): `{', '.join(sp)}`")

    lines.extend(
        [
            "",
            "## 2. Custom English Experimental Dataset (`data/custom_audio/`)",
            f"- **Validation status:** {'PASSED' if custom_report['is_valid'] else 'ISSUES FOUND'}",
            f"- **Total recordings:** {custom_report['total_records']}",
            f"- **Speaker IDs:** Not provided (`unknown` — suitable only for exploratory LOO / cross-language testing, not speaker-independent generalization claims).",
            f"- **Classes present:** {custom_report['class_counts']}",
            f"- **Missing from 7-emotion target schema:** {custom_report['class_coverage'].get('missing_from_target_seven', [])}",
            f"- **Active speech duration after trimming (s):** {custom_report['duration_stats_sec']}",
            "",
        ]
    )

    if not custom_df.empty:
        lines.append(
            "> **Note:** In `custom_audio`, `Sad` recordings (~8–9 s) are substantially longer than `Angry` and `Happy` recordings (~3–4 s), which is a potential confounding factor."
        )

    md_path.write_text("\n".join(lines), encoding="utf-8")
